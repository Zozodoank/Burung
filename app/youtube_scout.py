"""Anti-bot YouTube scout, low-res stream frame sampler, phash dedup, and partial HD downloader."""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import imagehash

from app import PROJECT_ROOT, resolve_binary, resolve_binary_or_name, run_tracked_subprocess, safe_cleanup
from app.cost_tracker import JobCostTracker
from app.db import DatabaseManager
from app.vision_judge import (
    AccumulationResult,
    EvaluatedCandidate,
    UsableClip,
    VisionJudge,
    build_contact_sheet_9x16,
    is_perceptual_duplicate,
)

FORBIDDEN_TITLE_KEYWORDS: tuple[str, ...] = (
    "compilation",
    "meme",
    "funny",
    "cartoon",
    "animation",
    "ai generated",
    "minecraft",
    "game",
    "hunting",
    "cooking",
    "recipe",
    "mukbang",
    "pet shop",
    "in cage",
    "for sale",
    "#shorts",
    # Talking-head / presenter / vlog / text-heavy / music-visualizer rejections
    "vlog",
    "reaction",
    "review",
    "interview",
    "explained",
    "top 10",
    "top 5",
    "facts about",
    "tier list",
    "behind the scenes",
    "presenter",
    "photographer",
    "photography",
    "how to film",
    "camera",
    "nikon",
    "canon",
    "sony",
    "relaxing music",
    "sleep music",
    "meditation",
    "soundscape",
    "visualizer",
    "waveform",
    "lyrics",
    "subtitled",
    "with subtitles",
    "podcast",
    "backyard",
    "farm",
    "breeding",
    "coop",
    "pet bird",
)


NETWORK_ERROR_PATTERNS: tuple[str, ...] = (
    "temporary failure in name resolution",
    "failed to resolve",
    "name or service not known",
    "getaddrinfo failed",
    "network is unreachable",
    "no route to host",
    "failed to establish a new connection",
    "connection refused",
    "connection reset by peer",
    "unable to download api page",
)

YOUTUBE_BOT_PATTERNS: tuple[str, ...] = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you\u2019re not a bot",
    "confirm you're not a bot",
    "confirm you are not a bot",
)


class NetworkUnavailableError(RuntimeError):
    """Raised when internet/DNS is temporarily unavailable so worker pauses instead of skipping species."""


class YouTubeBotBlockedError(RuntimeError):
    """Raised when YouTube triggers an anti-bot sign-in gate so worker pauses instead of wiping the queue."""


def is_network_error_text(text: str) -> bool:
    low = (text or "").lower()
    return any(pat in low for pat in NETWORK_ERROR_PATTERNS)


def is_youtube_bot_error_text(text: str) -> bool:
    low = (text or "").lower()
    return any(pat in low for pat in YOUTUBE_BOT_PATTERNS)


@dataclass
class ScoutCandidateMeta:
    video_id: str
    url: str
    title: str
    duration_sec: float
    max_height: int
    lowres_stream_url: Optional[str] = None
    hd_stream_url: Optional[str] = None
    hd_stream_ext: str = "mp4"
    hd_user_agent: Optional[str] = None


def pick_best_hd_stream_format(
    formats: Sequence[dict[str, Any]],
    *,
    max_height: int = 1080,
) -> Optional[tuple[str, str, Optional[str]]]:
    """Select the fastest direct HTTPS 1080p (or <=1440p) stream URL, preferring H.264 mp4 over heavy 4K AV1/VP9."""
    cap = max(1080, min(1440, int(max_height)))
    best_key: Optional[tuple[int, int, int, float]] = None
    best_result: Optional[tuple[str, str, Optional[str]]] = None

    for fmt in formats:
        vcodec = str(fmt.get("vcodec") or "").lower()
        if not vcodec or vcodec == "none":
            continue
        url = fmt.get("url")
        if not url:
            continue
        proto = str(fmt.get("protocol") or "").lower()
        if proto not in ("https", "http"):
            continue
        height = int(fmt.get("height") or 0)
        if height < 1080 or height > max(cap, 1440):
            continue

        ext = str(fmt.get("ext") or "mp4").lower()
        is_h264_mp4 = vcodec.startswith("avc1") and ext == "mp4"
        within_target = height <= cap
        tbr = float(fmt.get("tbr") or fmt.get("vbr") or 0.0)
        # Prefer: target-height (1080p) -> H.264 MP4 (fast decode & range seek) -> MP4 container -> clean bitrate
        rank_key = (
            1 if within_target else 0,
            2 if is_h264_mp4 else (1 if ext == "mp4" else 0),
            1 if height == 1080 else 0,
            tbr if tbr <= 12000 else (12000.0 - (tbr - 12000.0) * 0.01),
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            headers = fmt.get("http_headers") if isinstance(fmt.get("http_headers"), dict) else {}
            ua = str(headers.get("User-Agent") or "").strip() or None
            out_ext = "mp4" if is_h264_mp4 else ("mp4" if ext == "mp4" and not vcodec.startswith("vp9") else "mkv")
            best_result = (str(url), out_ext, ua)

    return best_result


@dataclass
class DownloadedClipSegment:
    file_path: Path
    video_id: str
    action_tag: str
    visual_quality_score: float
    local_start_sec: float
    local_end_sec: float
    source_start_sec: float
    source_end_sec: float

    @property
    def duration(self) -> float:
        return max(0.0, self.local_end_sec - self.local_start_sec)


def select_clips_for_download(
    clips: Sequence[UsableClip],
    *,
    max_total_sec: float = 180.0,
    max_single_slice_sec: float = 34.0,
) -> list[UsableClip]:
    """Select diverse non-overlapping clips capped at ~max_total_sec to maximize scene variety & cut scrub API cost."""
    valid = [c for c in clips if c.duration >= 3.5]
    if not valid:
        return []

    total_all = sum(c.duration for c in valid)
    if total_all <= max_total_sec + 10.0:
        return list(valid)

    # Break very long monolithic spans (e.g. 500s continuous doc) into evenly distributed slices across timeline
    expanded: list[UsableClip] = []
    for clip in valid:
        if clip.duration <= max_single_slice_sec * 1.4:
            expanded.append(clip)
            continue
        # Distribute slices evenly across the entire clip timeline so opening, middle, and ending scenes are covered
        num_slices = min(6, max(2, int(round(min(clip.duration, max_total_sec) / 28.0))))
        slice_len = min(max_single_slice_sec, clip.duration / num_slices)
        if num_slices == 1 or clip.duration <= slice_len:
            expanded.append(clip)
            continue
        usable_span = clip.duration - slice_len
        step = usable_span / max(1, num_slices - 1)
        last_end = -1.0
        for k in range(num_slices):
            s_start = round(clip.start_sec + k * step, 2)
            s_start = max(s_start, last_end)
            s_end = round(min(clip.end_sec, s_start + slice_len), 2)
            if s_end - s_start >= 3.5:
                expanded.append(
                    UsableClip(
                        video_id=clip.video_id,
                        video_url=clip.video_url,
                        video_duration=clip.video_duration,
                        start_sec=s_start,
                        end_sec=s_end,
                        action_tag=clip.action_tag,
                        visual_quality_score=clip.visual_quality_score,
                    )
                )
                last_end = s_end

    # Round-robin across action_tags (highest quality first) until reaching max_total_sec
    buckets: dict[str, list[UsableClip]] = {}
    for clip in sorted(expanded, key=lambda c: (-c.visual_quality_score, c.start_sec)):
        buckets.setdefault(clip.action_tag, []).append(clip)

    selected: list[UsableClip] = []
    accum = 0.0
    tag_keys = list(buckets.keys())
    while tag_keys and accum < max_total_sec:
        next_keys: list[str] = []
        for tag in tag_keys:
            if accum >= max_total_sec:
                break
            q = buckets[tag]
            if not q:
                continue
            cand = q.pop(0)
            rem = max_total_sec - accum
            if cand.duration <= rem + 6.0:
                selected.append(cand)
                accum += cand.duration
            elif rem >= 6.0:
                trimmed = UsableClip(
                    video_id=cand.video_id,
                    video_url=cand.video_url,
                    video_duration=cand.video_duration,
                    start_sec=cand.start_sec,
                    end_sec=round(cand.start_sec + rem, 2),
                    action_tag=cand.action_tag,
                    visual_quality_score=cand.visual_quality_score,
                )
                selected.append(trimmed)
                accum += trimmed.duration
            if q:
                next_keys.append(tag)
        tag_keys = next_keys

    selected.sort(key=lambda c: (c.video_id, c.start_sec))
    return selected


class YouTubeScout:
    """2-stage bandwidth-saving YouTube scout: low-res 9:16 sampling -> partial HD download."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._last_search_ts: float = 0.0
        self._warned_missing_js_runtime: bool = False
        self._logged_auto_cookies: bool = False
        self._hd_stream_cache: dict[str, tuple[str, str, Optional[str]]] = {}

    def _detect_js_runtime(self) -> Optional[str]:
        """Locate Deno, Node.js, or Bun on Ubuntu/Linux so yt-dlp unlocks 1080p/4K EJS streams."""
        home = Path.home()

        deno_extras: list[Path] = [
            home / ".deno" / "bin" / "deno",
            home / ".local" / "bin" / "deno",
            Path("/usr/local/bin/deno"),
            Path("/usr/bin/deno"),
            Path("/snap/bin/deno"),
        ]
        if os.name == "nt":
            deno_extras.extend(
                [
                    home / ".deno" / "bin" / "deno.exe",
                    Path(os.getenv("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "deno.exe",
                ]
            )
        deno_bin = resolve_binary("deno", extra_candidates=deno_extras)
        if deno_bin:
            return f"deno:{Path(deno_bin).resolve()}"

        node_extras: list[Path] = [
            home / ".volta" / "bin" / "node",
            Path("/usr/local/bin/node"),
            Path("/usr/bin/node"),
            Path("/snap/bin/node"),
        ]
        # Support nvm / fnm user-installed Node.js versions on Ubuntu
        nvm_versions = home / ".nvm" / "versions" / "node"
        if nvm_versions.is_dir():
            for ver_dir in sorted(nvm_versions.iterdir(), reverse=True):
                cand = ver_dir / "bin" / "node"
                if cand.is_file():
                    node_extras.append(cand)
                    break
        fnm_versions = home / ".local" / "share" / "fnm" / "node-versions"
        if fnm_versions.is_dir():
            for ver_dir in sorted(fnm_versions.iterdir(), reverse=True):
                cand = ver_dir / "installation" / "bin" / "node"
                if cand.is_file():
                    node_extras.append(cand)
                    break
        if os.name == "nt":
            node_extras.append(Path(os.getenv("ProgramFiles", "C:/Program Files")) / "nodejs" / "node.exe")

        node_bin = resolve_binary("node", extra_candidates=node_extras)
        if node_bin:
            return f"node:{Path(node_bin).resolve()}"

        bun_bin = resolve_binary(
            "bun",
            extra_candidates=(home / ".bun" / "bin" / "bun", Path("/usr/local/bin/bun")),
        )
        if bun_bin:
            return f"bun:{Path(bun_bin).resolve()}"

        return None

    def _ytdlp_base_cmd(self) -> list[str]:
        cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--socket-timeout", "30"]
        cookies_file = os.getenv("YTDLP_COOKIES_FILE", "").strip()
        cookies_browser = os.getenv("YTDLP_COOKIES_BROWSER", "").strip()
        player_client = os.getenv("YTDLP_PLAYER_CLIENT", "").strip()

        js_runtime = self._detect_js_runtime()
        if js_runtime:
            cmd.extend(["--js-runtimes", js_runtime, "--remote-components", "ejs:github"])
        elif not self._warned_missing_js_runtime:
            self._warned_missing_js_runtime = True
            self.db.add_log(
                "WARNING",
                "SCOUT",
                "Neither Deno, Node.js, nor Bun detected in PATH: yt-dlp may only see <=720p YouTube streams. "
                "Run ./install_ubuntu.sh to install Deno automatically and unlock 1080p/4K.",
            )

        if player_client:
            cmd.extend(["--extractor-args", f"youtube:player_client={player_client}"])

        if cookies_file:
            cookie_path = Path(cookies_file).expanduser()
            if not cookie_path.is_absolute():
                cookie_path = PROJECT_ROOT / cookie_path
            if cookie_path.is_file():
                cmd.extend(["--cookies", str(cookie_path)])
            else:
                self.db.add_log(
                    "WARNING",
                    "SCOUT",
                    f"YTDLP_COOKIES_FILE configured but not found: {cookie_path}",
                )
        elif cookies_browser:
            cmd.extend(["--cookies-from-browser", cookies_browser])
        else:
            default_cookies = PROJECT_ROOT / "cookies.txt"
            if default_cookies.is_file() and default_cookies.stat().st_size > 0:
                cmd.extend(["--cookies", str(default_cookies)])
                if not self._logged_auto_cookies:
                    self._logged_auto_cookies = True
                    self.db.add_log(
                        "INFO",
                        "SCOUT",
                        f"Auto-detected YouTube cookies file: {default_cookies.name}",
                    )

        return cmd

    async def _anti_bot_jitter(
        self, cancel_event: Optional[asyncio.Event] = None
    ) -> None:
        """Enforce random 3-6.5 second jitter between yt-dlp search calls."""
        if self._last_search_ts > 0:
            delay = random.uniform(3.0, 6.5)
            elapsed = time.monotonic() - self._last_search_ts
            remaining = delay - elapsed
            if remaining > 0:
                self.db.add_log(
                    "INFO",
                    "SCOUT",
                    f"Anti-bot pacing jitter: waiting {remaining:.1f}s before next search...",
                )
                while remaining > 0:
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("Cancelled during scout jitter")
                    step = min(0.5, remaining)
                    await asyncio.sleep(step)
                    remaining -= step
        self._last_search_ts = time.monotonic()

    @staticmethod
    def is_title_allowed(title: str) -> bool:
        lower = (title or "").lower()
        return not any(word in lower for word in FORBIDDEN_TITLE_KEYWORDS)

    @staticmethod
    def is_source_duration_allowed(
        duration_sec: float,
        *,
        min_duration_sec: float = 150.0,
        max_duration_sec: float = 900.0,
    ) -> bool:
        """Enforce minimum source duration (>= 150s / 2.5 min) so unique non-repeating clips are abundant."""
        try:
            dur = float(duration_sec)
        except (TypeError, ValueError):
            return False
        return float(min_duration_sec) <= dur <= float(max_duration_sec)

    @staticmethod
    def build_queries(species: dict[str, Any], *, include_extended: bool = False) -> list[str]:
        common = str(species["common_name"]).strip()
        scientific = str(species["scientific_name"]).strip()
        base = [
            f"{common} wildlife documentary 4k",
            f"{common} wild behavior nature",
            f"{scientific} in the wild",
        ]
        if include_extended:
            base.extend(
                [
                    f"{common} bird footage 4k nature",
                    f"{common} close up wild animal",
                ]
            )
        return base

    async def _search_flat_metadata(
        self,
        query: str,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> list[dict[str, Any]]:
        """Run yt-dlp --flat-playlist --dump-json ytsearch10:<query> without downloading."""
        await self._anti_bot_jitter(cancel_event)
        cmd = self._ytdlp_base_cmd() + [
            "--flat-playlist",
            "--dump-json",
            "--ignore-errors",
            f"ytsearch10:{query}",
        ]
        rc, stdout, stderr = await run_tracked_subprocess(
            cmd,
            timeout=60.0,
            cancel_event=cancel_event,
        )
        entries: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        if rc != 0 and not entries and stderr.strip():
            err_txt = stderr.strip()
            if is_youtube_bot_error_text(err_txt):
                raise YouTubeBotBlockedError(
                    "YouTube anti-bot gate triggered ('Sign in to confirm you're not a bot'). "
                    "Export fresh cookies.txt from a logged-in YouTube browser session and restart batch."
                )
            if is_network_error_text(err_txt):
                raise NetworkUnavailableError(
                    f"Internet/DNS error reaching YouTube during search: {err_txt[:180]}"
                )
            self.db.add_log(
                "WARNING",
                "SCOUT",
                f"yt-dlp search warning for '{query}': {err_txt[:200]}",
            )
        self._last_search_ts = time.monotonic()
        return entries

    async def _inspect_video_streams(
        self,
        video_id: str,
        cancel_event: Optional[asyncio.Event] = None,
        *,
        min_duration_sec: float = 150.0,
        max_duration_sec: float = 900.0,
    ) -> Optional[ScoutCandidateMeta]:
        """Verify >=1080p availability (preferring 1440p/2160p) and locate <=480p stream URL."""
        url = f"https://www.youtube.com/watch?v={video_id}"
        cmd = self._ytdlp_base_cmd() + [
            "--dump-json",
            "--no-playlist",
            "--skip-download",
            url,
        ]
        try:
            rc, stdout, stderr = await run_tracked_subprocess(
                cmd,
                timeout=45.0,
                cancel_event=cancel_event,
            )
        except TimeoutError:
            self.db.add_log("WARNING", "SCOUT", f"Metadata probe timed out for {video_id}.")
            return None

        if rc != 0 or not stdout.strip():
            err_full = stderr.strip()
            if is_youtube_bot_error_text(err_full):
                raise YouTubeBotBlockedError(
                    f"YouTube anti-bot gate triggered while probing {video_id} ('Sign in to confirm you're not a bot'). "
                    f"Export fresh cookies.txt and restart batch."
                )
            if is_network_error_text(err_full):
                raise NetworkUnavailableError(
                    f"Internet/DNS error while probing {video_id}: {err_full[:180]}"
                )
            err_snippet = err_full.splitlines()[-1][:200] if err_full else f"exit code {rc}"
            self.db.add_log(
                "WARNING",
                "SCOUT",
                f"Metadata probe failed for {video_id}: {err_snippet}",
            )
            return None

        try:
            info = json.loads(stdout.splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            return None

        if info.get("is_live") or info.get("was_live"):
            return None

        duration = float(info.get("duration") or 0.0)
        title = str(info.get("title") or "").strip()
        if (
            not self.is_source_duration_allowed(
                duration,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
            )
            or not self.is_title_allowed(title)
        ):
            return None

        formats = info.get("formats") or []
        max_height = 0
        best_lowres_url: Optional[str] = None
        best_lowres_height = 0

        for fmt in formats:
            vcodec = fmt.get("vcodec")
            if not vcodec or vcodec == "none":
                continue
            height = int(fmt.get("height") or 0)
            if height > max_height:
                max_height = height

            proto = str(fmt.get("protocol") or "")
            fmt_url = fmt.get("url")
            if (
                fmt_url
                and height > 0
                and height <= 480
                and proto in ("https", "http")
                and height >= best_lowres_height
            ):
                best_lowres_height = height
                best_lowres_url = str(fmt_url)

        if max_height < 1080:
            self.db.add_log(
                "INFO",
                "SCOUT",
                f"Rejected {video_id}: max resolution {max_height}p (< 1080p).",
            )
            return None

        hd_info = pick_best_hd_stream_format(formats, max_height=1080)
        if hd_info is not None:
            self._hd_stream_cache[video_id] = hd_info

        return ScoutCandidateMeta(
            video_id=video_id,
            url=url,
            title=title,
            duration_sec=duration,
            max_height=max_height,
            lowres_stream_url=best_lowres_url,
            hd_stream_url=hd_info[0] if hd_info else None,
            hd_stream_ext=hd_info[1] if hd_info else "mp4",
            hd_user_agent=hd_info[2] if hd_info else None,
        )

    async def _resolve_hd_stream_url(
        self,
        video_id: str,
        video_url: str,
        *,
        max_height: int = 1080,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Optional[tuple[str, str, Optional[str]]]:
        """Resolve a direct HTTPS 1080p/<=1440p video stream URL ONCE per video_id for fast FFmpeg cuts."""
        cmd = self._ytdlp_base_cmd() + [
            "--dump-json",
            "--no-playlist",
            "--skip-download",
            video_url,
        ]
        try:
            rc, stdout, _ = await run_tracked_subprocess(
                cmd,
                timeout=40.0,
                cancel_event=cancel_event,
            )
        except TimeoutError:
            return None
        if rc != 0 or not stdout.strip():
            return None
        try:
            info = json.loads(stdout.splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            return None
        hd_info = pick_best_hd_stream_format(info.get("formats") or [], max_height=max_height)
        if hd_info is not None:
            self._hd_stream_cache[video_id] = hd_info
        return hd_info

    async def _resolve_lowres_stream_url(
        self,
        video_url: str,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Optional[str]:
        """Retrieve a direct <=480p stream URL via yt-dlp -g."""
        cmd = self._ytdlp_base_cmd() + [
            "-g",
            "--no-playlist",
            "-f",
            "bestvideo[height<=480][protocol^=http]/bestvideo[height<=480]/best[height<=480]",
            video_url,
        ]
        try:
            rc, stdout, _ = await run_tracked_subprocess(
                cmd,
                timeout=35.0,
                cancel_event=cancel_event,
            )
        except TimeoutError:
            return None
        if rc != 0:
            return None
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip().startswith("http")]
        return lines[0] if lines else None

    async def _extract_16_frames_lowres(
        self,
        candidate: ScoutCandidateMeta,
        job_dir: Path,
        cancel_event: Optional[asyncio.Event] = None,
        num_frames: int = 25,
    ) -> list[tuple[float, Path]]:
        """Extract 25 evenly spaced frames (3%-97%) from low-res stream URL, with 360p temp fallback."""
        frames_dir = job_dir / f"frames_{candidate.video_id}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        count = max(16, int(num_frames))
        timestamps = [
            round(candidate.duration_sec * (0.03 + (0.94 * idx / max(1, count - 1))), 2)
            for idx in range(count)
        ]

        stream_url = candidate.lowres_stream_url or await self._resolve_lowres_stream_url(
            candidate.url, cancel_event=cancel_event
        )
        extracted: list[tuple[float, Path]] = []

        if stream_url:
            sem = asyncio.Semaphore(6)

            async def _grab_remote(idx: int, ts: float) -> Optional[tuple[float, Path]]:
                out_jpg = frames_dir / f"f_{idx:02d}.jpg"
                cmd = [
                    resolve_binary_or_name("ffmpeg"),
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-reconnect",
                    "1",
                    "-reconnect_streamed",
                    "1",
                    "-reconnect_delay_max",
                    "5",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    stream_url,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(out_jpg),
                ]
                async with sem:
                    try:
                        rc, _, _ = await run_tracked_subprocess(
                            cmd,
                            timeout=12.0,
                            cancel_event=cancel_event,
                        )
                    except TimeoutError:
                        return None
                if rc == 0 and out_jpg.exists() and out_jpg.stat().st_size > 1024:
                    return (ts, out_jpg)
                return None

            results = await asyncio.gather(
                *[_grab_remote(i, ts) for i, ts in enumerate(timestamps)]
            )
            extracted = [r for r in results if r is not None]

        # Fallback ONLY if direct stream seeking yielded < 60% frames (15/25); preserve direct frames if fallback fails
        min_direct = max(12, int(count * 0.6))
        if len(extracted) < min_direct:
            self.db.add_log(
                "INFO",
                "SCOUT",
                f"Direct low-res stream seek yielded {len(extracted)}/{count} frames for {candidate.video_id}; "
                f"trying quick 360p fallback (45s cap)...",
            )
            temp_360_tpl = job_dir / f"lowres_{candidate.video_id}.%(ext)s"
            dl_cmd = self._ytdlp_base_cmd() + [
                "--no-playlist",
                "--no-part",
                "-f",
                "bestvideo[height<=360][ext=mp4]/bestvideo[height<=360]/worst[height>=240]/worst",
                "-o",
                str(temp_360_tpl),
                candidate.url,
            ]
            try:
                try:
                    rc, _, stderr = await run_tracked_subprocess(
                        dl_cmd,
                        timeout=45.0,
                        cancel_event=cancel_event,
                    )
                except TimeoutError:
                    self.db.add_log(
                        "WARNING",
                        "SCOUT",
                        f"Temporary 360p fallback timed out after 45s for {candidate.video_id}; keeping {len(extracted)} direct frame(s).",
                    )
                    rc, stderr = -1, "timeout"

                temp_files = sorted(job_dir.glob(f"lowres_{candidate.video_id}.*"))
                if rc == 0 and temp_files:
                    local_src = temp_files[0]
                    fallback_extracted: list[tuple[float, Path]] = []
                    for idx, ts in enumerate(timestamps):
                        out_jpg = frames_dir / f"f_{idx:02d}.jpg"
                        cmd = [
                            resolve_binary_or_name("ffmpeg"),
                            "-y",
                            "-nostdin",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-ss",
                            f"{ts:.2f}",
                            "-i",
                            str(local_src),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "3",
                            str(out_jpg),
                        ]
                        try:
                            f_rc, _, _ = await run_tracked_subprocess(
                                cmd,
                                timeout=12.0,
                                cancel_event=cancel_event,
                            )
                            if f_rc == 0 and out_jpg.exists() and out_jpg.stat().st_size > 1024:
                                fallback_extracted.append((ts, out_jpg))
                        except TimeoutError:
                            continue
                    if len(fallback_extracted) > len(extracted):
                        extracted = fallback_extracted
                elif rc != -1:
                    self.db.add_log(
                        "WARNING",
                        "SCOUT",
                        f"Temporary 360p fallback failed for {candidate.video_id}: {stderr.strip()[:160]}",
                    )
            finally:
                for tmp in sorted(job_dir.glob(f"lowres_{candidate.video_id}.*")):
                    safe_cleanup(tmp)

        return extracted

    async def scout_and_judge_species(
        self,
        *,
        species: dict[str, Any],
        job_id: str,
        job_dir: Path,
        vision_judge: VisionJudge,
        cancel_event: Optional[asyncio.Event] = None,
        on_inspector_update: Optional[Callable[[dict[str, Any]], None]] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
        exclude_video_ids: Optional[set[str]] = None,
        prior_hash_sets: Optional[list[list[imagehash.ImageHash]]] = None,
        target_clean_sec_override: Optional[float] = None,
        include_extended_queries: bool = False,
        max_candidates_override: Optional[int] = None,
    ) -> AccumulationResult:
        """Stage 1: Search YouTube, sample 9:16 grids, phash dedup, and accumulate candidates (supports multi-round top-up)."""
        queries = self.build_queries(species, include_extended=include_extended_queries)
        seen_ids: set[str] = set(exclude_video_ids or ())
        raw_candidates: list[dict[str, Any]] = []

        # Collect leads across rotated queries and verify >=1080p stream availability
        # Inspect at most max_candidates + 1 HD videos (avoids wasting minutes probing 8 videos before judging #1)
        hd_candidates: list[ScoutCandidateMeta] = []
        max_candidates = (
            max(1, int(max_candidates_override))
            if max_candidates_override is not None
            else vision_judge.max_candidates_per_species
        )
        target_hd_pool = max_candidates + 1
        min_source_dur = float(getattr(vision_judge, "min_source_video_duration_sec", 150.0))
        max_source_dur = float(getattr(vision_judge, "max_source_video_duration_sec", 900.0))
        effective_target_sec = (
            max(20.0, float(target_clean_sec_override))
            if target_clean_sec_override is not None
            else vision_judge.target_clean_duration_sec
        )

        for q_idx, query in enumerate(queries, start=1):
            self.db.add_log(
                "INFO",
                "SCOUT",
                f"Query {q_idx}/{len(queries)} for {species['common_name']} "
                f"(source >= {int(min_source_dur)}s): \"{query}\"",
            )
            results = await self._search_flat_metadata(query, cancel_event=cancel_event)
            query_leads: list[dict[str, Any]] = []
            for item in results:
                vid = str(item.get("id") or "").strip()
                title = str(item.get("title") or "").strip()
                duration = item.get("duration")

                if not vid or vid in seen_ids:
                    continue
                seen_ids.add(vid)

                if self.db.is_video_processed(vid):
                    continue
                if not self.is_title_allowed(title):
                    continue
                if duration is not None:
                    if not self.is_source_duration_allowed(
                        duration,
                        min_duration_sec=min_source_dur,
                        max_duration_sec=max_source_dur,
                    ):
                        continue

                query_leads.append(item)
                raw_candidates.append(item)

            for lead_idx, lead in enumerate(query_leads):
                if len(hd_candidates) >= target_hd_pool:
                    break
                if lead_idx > 0:
                    await asyncio.sleep(random.uniform(0.4, 0.9))
                meta = await self._inspect_video_streams(
                    str(lead["id"]),
                    cancel_event=cancel_event,
                    min_duration_sec=min_source_dur,
                    max_duration_sec=max_source_dur,
                )
                if meta is not None:
                    hd_candidates.append(meta)

            if len(hd_candidates) >= target_hd_pool:
                break

        if not raw_candidates:
            self.db.add_log(
                "WARNING",
                "SCOUT",
                f"No eligible YouTube candidates (>= {int(min_source_dur)}s) found for {species['common_name']}.",
            )
            return AccumulationResult(
                passed=False,
                weighted_clean_percent=0.0,
                total_usable_seconds=0.0,
                summary_reason=f"No eligible YouTube videos (>= {int(min_source_dur)}s) passed metadata filters.",
            )

        # Prefer clean >=1080p/1440p sources with richer duration (capped at 480s) for maximum unique shot variety
        hd_candidates.sort(key=lambda c: (min(c.max_height, 1440), min(c.duration_sec, 480.0)), reverse=True)

        if not hd_candidates:
            return AccumulationResult(
                passed=False,
                weighted_clean_percent=0.0,
                total_usable_seconds=0.0,
                summary_reason="No candidates offered >=1080p video streams.",
            )

        evaluated: list[EvaluatedCandidate] = []
        shared_hashes: list[list[imagehash.ImageHash]] = (
            prior_hash_sets if prior_hash_sets is not None else []
        )
        latest_result = AccumulationResult(
            passed=False,
            weighted_clean_percent=0.0,
            total_usable_seconds=0.0,
            summary_reason="All HD candidates failed frame sampling or were perceptual duplicates.",
        )

        for cand in hd_candidates:
            if len(evaluated) >= max_candidates:
                break
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Scout cancelled")

            self.db.add_log(
                "INFO",
                "SCOUT",
                f"Sampling 25 low-res frames ({cand.max_height}p HD available): "
                f"[{cand.video_id}] {cand.title[:70]}",
            )
            frames = await self._extract_16_frames_lowres(
                cand, job_dir, cancel_event=cancel_event, num_frames=25
            )
            if len(frames) < 12:
                self.db.add_log(
                    "WARNING",
                    "SCOUT",
                    f"Skipping {cand.video_id}: extracted only {len(frames)}/25 frames.",
                )
                continue

            grid_path = job_dir / f"grid_{cand.video_id}.jpg"
            grid_web_url = f"/temp/{job_id}/grid_{cand.video_id}.jpg"
            _, frame_hashes = await asyncio.to_thread(
                build_contact_sheet_9x16,
                frames,
                grid_path,
            )
            # Clean raw single-frame JPEGs immediately; contact sheet is preserved for preview
            safe_cleanup(job_dir / f"frames_{cand.video_id}")

            if is_perceptual_duplicate(frame_hashes, shared_hashes, max_hamming_distance=8):
                self.db.add_log(
                    "WARNING",
                    "SCOUT",
                    f"Duplicate/re-upload detected via phash (Hamming <= 8): {cand.video_id} — skipped before Vision call.",
                )
                self.db.record_processed_video(
                    video_id=cand.video_id,
                    species_id=species["id"],
                    title=cand.title,
                    clean_ratio=0.0,
                    usable_seconds=0.0,
                    verdict="duplicate",
                )
                continue

            shared_hashes.append(frame_hashes)
            cand_idx = len(evaluated) + 1

            # Broadcast preview immediately while Vision Pool evaluates the grid
            if on_inspector_update is not None:
                on_inspector_update(
                    {
                        "species": species,
                        "latest_grid_url": grid_web_url,
                        "evaluating_video_id": cand.video_id,
                        "evaluating_title": cand.title,
                        "candidates": [
                            {
                                "index": e.index,
                                "video_id": e.video_id,
                                "title": e.title,
                                "clean_percentage": e.clean_percentage,
                                "usable_seconds": e.usable_seconds,
                                "accepted": e.accepted,
                                "verdict": e.verdict,
                                "vision_model": e.vision_model_used,
                            }
                            for e in evaluated
                        ],
                        "weighted_clean_percent": latest_result.weighted_clean_percent,
                        "accumulated_seconds": latest_result.total_usable_seconds,
                        "min_clean_percent": vision_judge.min_clean_percent,
                        "target_clean_duration_sec": effective_target_sec,
                    }
                )

            sampled_ts = [ts for ts, _ in frames]
            eval_cand = await vision_judge.evaluate_contact_sheet(
                species=species,
                candidate_index=cand_idx,
                video_id=cand.video_id,
                video_url=cand.url,
                video_title=cand.title,
                video_duration=cand.duration_sec,
                grid_path=grid_path,
                grid_web_url=grid_web_url,
                sampled_timestamps=sampled_ts,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                cost_tracker=cost_tracker,
            )
            evaluated.append(eval_cand)
            latest_result = vision_judge.evaluate_accumulation(
                evaluated,
                target_clean_duration_override=target_clean_sec_override,
            )

            if on_inspector_update is not None:
                on_inspector_update(
                    {
                        "species": species,
                        "latest_grid_url": grid_web_url,
                        "evaluating_video_id": None,
                        "evaluating_title": cand.title,
                        "candidates": [
                            {
                                "index": e.index,
                                "video_id": e.video_id,
                                "title": e.title,
                                "clean_percentage": e.clean_percentage,
                                "usable_seconds": e.usable_seconds,
                                "accepted": e.accepted,
                                "verdict": e.verdict,
                                "vision_model": e.vision_model_used,
                                "reject_reasons": e.reject_reasons[:3],
                            }
                            for e in evaluated
                        ],
                        "weighted_clean_percent": latest_result.weighted_clean_percent,
                        "accumulated_seconds": latest_result.total_usable_seconds,
                        "min_clean_percent": vision_judge.min_clean_percent,
                        "target_clean_duration_sec": effective_target_sec,
                    }
                )

            if latest_result.passed:
                self.db.add_log("INFO", "VISION", latest_result.summary_reason)
                break

        # Persist final verdicts for all evaluated videos into SQLite
        for ev in evaluated:
            final_verdict = ev.verdict if latest_result.passed else "rejected"
            self.db.record_processed_video(
                video_id=ev.video_id,
                species_id=species["id"],
                title=ev.title,
                clean_ratio=ev.clean_percentage,
                usable_seconds=ev.usable_seconds,
                verdict=final_verdict,
            )

        return latest_result

    async def _download_clip_direct_ffmpeg(
        self,
        *,
        stream_url: str,
        stream_ext: str,
        user_agent: Optional[str],
        pad_start: float,
        section_dur: float,
        out_base: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Optional[Path]:
        """Fast single-resolve HTTP range-seek cut via FFmpeg (-c:v copy -an), bypassing repeated yt-dlp+Deno boots."""
        ext = "mp4" if stream_ext == "mp4" else "mkv"
        out_path = out_base.with_suffix(f".{ext}")
        cmd: list[str] = [
            resolve_binary_or_name("ffmpeg"),
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
        ]
        if user_agent:
            cmd.extend(["-user_agent", user_agent])
        cmd.extend(
            [
                "-ss",
                f"{pad_start:.2f}",
                "-i",
                stream_url,
                "-t",
                f"{section_dur:.2f}",
                "-c:v",
                "copy",
                "-an",
            ]
        )
        if ext == "mp4":
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(out_path))

        timeout_sec = max(65.0, section_dur * 2.2)
        try:
            rc, _, _ = await run_tracked_subprocess(
                cmd,
                timeout=timeout_sec,
                cancel_event=cancel_event,
            )
        except TimeoutError:
            safe_cleanup(out_path)
            return None

        if rc == 0 and out_path.exists() and out_path.stat().st_size > 32_768:
            return out_path
        safe_cleanup(out_path)
        return None

    async def download_approved_sections(
        self,
        clips: Sequence[UsableClip],
        job_dir: Path,
        cancel_event: Optional[asyncio.Event] = None,
        *,
        max_total_sec: float = 180.0,
        max_height: int = 1080,
    ) -> list[DownloadedClipSegment]:
        """Stage 2: Resolve HD stream URL ONCE per video_id -> fast concurrent FFmpeg cuts (yt-dlp fallback)."""
        dl_dir = job_dir / "hd_clips"
        dl_dir.mkdir(parents=True, exist_ok=True)

        selected_clips = select_clips_for_download(clips, max_total_sec=max_total_sec)
        if len(selected_clips) != len(clips) or sum(c.duration for c in selected_clips) + 1.0 < sum(c.duration for c in clips):
            self.db.add_log(
                "INFO",
                "SCOUT",
                f"Balanced Stage 2 selection: {len(selected_clips)} diverse clip section(s) "
                f"({sum(c.duration for c in selected_clips):.1f}s from {sum(c.duration for c in clips):.1f}s approved) "
                f"for maximum scene variety & lean Vision scrub cost.",
            )

        # Ensure every unique video_id has a cached direct 1080p/<=1440p stream URL (1 resolve per video, not per clip!)
        resolved_streams: dict[str, Optional[tuple[str, str, Optional[str]]]] = {}
        refreshed_vids: set[str] = set()
        for clip in selected_clips:
            if clip.video_id in resolved_streams:
                continue
            cached = self._hd_stream_cache.get(clip.video_id)
            if cached is not None:
                resolved_streams[clip.video_id] = cached
            else:
                resolved_streams[clip.video_id] = await self._resolve_hd_stream_url(
                    clip.video_id,
                    clip.video_url,
                    max_height=max_height,
                    cancel_event=cancel_event,
                )
                refreshed_vids.add(clip.video_id)

        format_spec = (
            f"bestvideo[height=1080][vcodec^=avc1][ext=mp4]/"
            f"bestvideo[height>=1080][height<={max(1080, min(1440, max_height))}][ext=mp4]/"
            f"bestvideo[height=1080]/"
            f"bestvideo[height>=1080][height<=1440]/"
            f"bestvideo[height>=1080]"
        )

        refresh_lock = asyncio.Lock()
        sem = asyncio.Semaphore(2)
        bot_gate_hit = False

        async def _fetch_one(idx: int, clip: UsableClip) -> Optional[DownloadedClipSegment]:
            nonlocal bot_gate_hit
            if bot_gate_hit:
                return None
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Partial HD download cancelled")

            pad_start = max(0.0, clip.start_sec - 1.5)
            pad_end = min(clip.video_duration, clip.end_sec + 1.5)
            section_dur = pad_end - pad_start
            if section_dur < 3.5:
                return None

            section_arg = f"*{pad_start:.2f}-{pad_end:.2f}"
            out_base = dl_dir / f"clip_{idx:02d}_{clip.video_id}"
            clip_file: Optional[Path] = None

            async with sem:
                if bot_gate_hit:
                    return None

                # Fast Path: Direct FFmpeg HTTP range-seek stream-copy (0 extra yt-dlp/Deno boots!)
                stream_info = resolved_streams.get(clip.video_id)
                if stream_info is not None:
                    self.db.add_log(
                        "INFO",
                        "SCOUT",
                        f"Fast HD cut [{idx + 1}/{len(selected_clips)}] {clip.video_id} "
                        f"({section_arg}, {section_dur:.1f}s, direct 1080p stream-copy, tag={clip.action_tag})...",
                    )
                    clip_file = await self._download_clip_direct_ffmpeg(
                        stream_url=stream_info[0],
                        stream_ext=stream_info[1],
                        user_agent=stream_info[2],
                        pad_start=pad_start,
                        section_dur=section_dur,
                        out_base=out_base,
                        cancel_event=cancel_event,
                    )
                    # If cached Stage 1 URL expired, refresh ONCE per video_id and retry fast cut
                    if clip_file is None:
                        async with refresh_lock:
                            if clip.video_id not in refreshed_vids:
                                refreshed_vids.add(clip.video_id)
                                resolved_streams[clip.video_id] = await self._resolve_hd_stream_url(
                                    clip.video_id,
                                    clip.video_url,
                                    max_height=max_height,
                                    cancel_event=cancel_event,
                                )
                        fresh_info = resolved_streams.get(clip.video_id)
                        if fresh_info is not None and fresh_info != stream_info:
                            clip_file = await self._download_clip_direct_ffmpeg(
                                stream_url=fresh_info[0],
                                stream_ext=fresh_info[1],
                                user_agent=fresh_info[2],
                                pad_start=pad_start,
                                section_dur=section_dur,
                                out_base=out_base,
                                cancel_event=cancel_event,
                            )

                # Reliable Fallback: yt-dlp --download-sections capped to 1080p/1440p (never bloated 4K) & 90s timeout
                if clip_file is None:
                    self.db.add_log(
                        "INFO",
                        "SCOUT",
                        f"Partial HD fallback [{idx + 1}/{len(selected_clips)}] {clip.video_id} "
                        f"({section_arg}, {section_dur:.1f}s, yt-dlp <=1440p, tag={clip.action_tag})...",
                    )
                    out_tpl = dl_dir / f"clip_{idx:02d}_{clip.video_id}.%(ext)s"
                    cmd_fast = self._ytdlp_base_cmd() + [
                        "--no-playlist",
                        "--no-part",
                        "-f",
                        format_spec,
                        "--download-sections",
                        section_arg,
                        "-o",
                        str(out_tpl),
                        clip.video_url,
                    ]
                    rc = -1
                    stderr = ""
                    fast_timeout = max(90.0, section_dur * 2.5)
                    try:
                        rc, _, stderr = await run_tracked_subprocess(
                            cmd_fast,
                            timeout=fast_timeout,
                            cancel_event=cancel_event,
                        )
                    except TimeoutError:
                        self.db.add_log(
                            "WARNING",
                            "SCOUT",
                            f"Partial HD fallback timed out after {int(fast_timeout)}s for {clip.video_id} ({section_arg}).",
                        )
                        return None

                    if is_youtube_bot_error_text(stderr):
                        bot_gate_hit = True
                        self.db.add_log(
                            "ERROR",
                            "SCOUT",
                            "YouTube anti-bot gate triggered ('Sign in to confirm you're not a bot'). "
                            "Export fresh cookies.txt from a logged-in YouTube browser session, then restart batch.",
                        )
                        raise YouTubeBotBlockedError(
                            "YouTube anti-bot gate triggered during HD download ('Sign in to confirm you're not a bot')."
                        )
                    if is_network_error_text(stderr):
                        raise NetworkUnavailableError(
                            f"Internet/DNS error during HD download for {clip.video_id}: {stderr.strip()[:160]}"
                        )

                    matches = sorted(dl_dir.glob(f"clip_{idx:02d}_{clip.video_id}.*"))
                    if rc != 0 or not matches:
                        self.db.add_log(
                            "WARNING",
                            "SCOUT",
                            f"Partial HD download failed for {clip.video_id} ({section_arg}): {stderr.strip()[:160]}",
                        )
                        return None
                    clip_file = matches[0]

            actual_dur = await self._probe_duration(clip_file, cancel_event=cancel_event)
            if actual_dur < 3.0:
                safe_cleanup(clip_file)
                return None

            # Map the clean interior region inside the padded downloaded file,
            # accounting for any leading keyframe overshoot from fast stream-copy.
            expected_padded = max(0.0, pad_end - pad_start)
            keyframe_overshoot = max(0.0, actual_dur - expected_padded) if actual_dur > expected_padded + 0.5 else 0.0
            lead_trim = min(
                max(0.0, (clip.start_sec - pad_start) + keyframe_overshoot),
                max(0.0, actual_dur - 3.5),
            )
            desired_len = clip.end_sec - clip.start_sec
            local_end = min(actual_dur, lead_trim + desired_len)
            if local_end - lead_trim < 3.0:
                lead_trim = 0.0
                local_end = actual_dur

            return DownloadedClipSegment(
                file_path=clip_file,
                video_id=clip.video_id,
                action_tag=clip.action_tag,
                visual_quality_score=clip.visual_quality_score,
                local_start_sec=round(lead_trim, 3),
                local_end_sec=round(local_end, 3),
                source_start_sec=clip.start_sec,
                source_end_sec=clip.end_sec,
            )

        results = await asyncio.gather(
            *[_fetch_one(idx, clip) for idx, clip in enumerate(selected_clips)]
        )
        return [seg for seg in results if seg is not None]

    async def _probe_duration(
        self,
        media_path: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> float:
        cmd = [
            resolve_binary_or_name("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
        try:
            rc, stdout, _ = await run_tracked_subprocess(
                cmd,
                timeout=20.0,
                cancel_event=cancel_event,
            )
            if rc == 0 and stdout.strip():
                return float(stdout.strip())
        except Exception:
            pass
        return 0.0
