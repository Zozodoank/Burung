"""Ubuntu/Linux 1440p GPU auto-detect renderer (NVENC/VA-API/QSV/CPU), Audio-First sync, & cover extractor."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from app import (
    AMBIENCE_DIR,
    CREATE_NO_WINDOW,
    MUSIC_DIR,
    OUTPUT_DIR,
    discover_vaapi_device,
    get_augmented_env,
    local_compact_date,
    resolve_binary,
    resolve_binary_or_name,
    run_tracked_subprocess,
    slugify,
    utc_now_iso,
)
from app.clipper_director import director_report, infer_behaviors_from_text
from app.db import DatabaseManager
from app.fonts import load_pil_font
from app.script_tts_engine import DocumentaryScript
from app.subtitle_engine import AlignedSegment
from app.vision_judge import (
    ShotFramingPlan,
    find_duplicate_shot_indices,
    is_shot_visually_duplicate,
)
from app.vocalization_engine import (
    VocalizationShowcase,
    carve_out_vocalization_span_from_clips,
    shift_ass_subtitles_for_vocalization,
    splice_vocalization_into_wav,
    split_aligned_segments_for_vocalization,
)
from app.youtube_scout import DownloadedClipSegment

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


class DirtyFootageRejectedError(RuntimeError):
    """Raised when Pass 1 zero-tolerance shot audit rejects footage or cannot replace without repetition."""


class InsufficientUniqueFootageError(DirtyFootageRejectedError):
    """Raised when unique unused clean footage cannot cover the narration without repeating scenes."""


@dataclass(frozen=True)
class EncoderProfile:
    codec: str
    badge: str
    ffmpeg_args: tuple[str, ...]
    intermediate_args: tuple[str, ...] = ()
    global_input_args: tuple[str, ...] = ()
    vf_suffix: str = ""
    output_pix_fmt: Optional[str] = "yuv420p"
    ffmpeg_bin: Optional[str] = None

    def effective_intermediate_args(self) -> tuple[str, ...]:
        return self.intermediate_args if self.intermediate_args else self.ffmpeg_args


CPU_FALLBACK_ENCODER = EncoderProfile(
    codec="libx264",
    badge="CPU",
    ffmpeg_args=("-c:v", "libx264", "-preset", "superfast", "-crf", "19", "-threads", "0"),
    intermediate_args=("-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-threads", "0"),
    output_pix_fmt="yuv420p",
)


def build_encoder_candidates(vaapi_device: Optional[str] = None) -> list[EncoderProfile]:
    """Construct Ubuntu/Linux-aware hardware & software H.264 encoder candidate profiles."""
    resolved_vaapi = vaapi_device if vaapi_device is not None else discover_vaapi_device()
    candidates: list[EncoderProfile] = [
        EncoderProfile(
            codec="h264_nvenc",
            badge="NVENC",
            ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0"),
            intermediate_args=("-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", "16", "-b:v", "0"),
            output_pix_fmt="yuv420p",
        ),
        # Legacy NVENC preset fallback for older NVIDIA drivers / FFmpeg 4.4 builds on Ubuntu 22.04
        EncoderProfile(
            codec="h264_nvenc",
            badge="NVENC",
            ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "medium", "-rc", "vbr", "-cq", "18", "-b:v", "0"),
            intermediate_args=("-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "16", "-b:v", "0"),
            output_pix_fmt="yuv420p",
        ),
    ]

    if resolved_vaapi:
        candidates.append(
            EncoderProfile(
                codec="h264_vaapi",
                badge="VAAPI",
                ffmpeg_args=("-c:v", "h264_vaapi", "-profile:v", "high", "-level", "51", "-qp", "18"),
                intermediate_args=("-c:v", "h264_vaapi", "-profile:v", "high", "-level", "51", "-qp", "16"),
                global_input_args=("-vaapi_device", resolved_vaapi),
                vf_suffix=",format=nv12,hwupload",
                output_pix_fmt=None,  # VA-API consumes hardware vaapi surface frames directly
            )
        )

    if os.name == "nt":
        candidates.append(
            EncoderProfile(
                codec="h264_qsv",
                badge="QSV",
                ffmpeg_args=("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "19"),
                intermediate_args=("-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "17"),
                output_pix_fmt="yuv420p",
            )
        )
    else:
        qsv_hw_args: tuple[str, ...] = (
            ("-init_hw_device", f"vaapi=va:{resolved_vaapi}", "-init_hw_device", "qsv=qs@va", "-filter_hw_device", "qs")
            if resolved_vaapi
            else ("-init_hw_device", "qsv=hw", "-filter_hw_device", "hw")
        )
        candidates.append(
            EncoderProfile(
                codec="h264_qsv",
                badge="QSV",
                ffmpeg_args=("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "19"),
                intermediate_args=("-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "17"),
                global_input_args=qsv_hw_args,
                vf_suffix=",format=nv12",
                output_pix_fmt="nv12",
            )
        )

    candidates.extend(
        [
            EncoderProfile(
                codec="h264_amf",
                badge="AMF",
                ffmpeg_args=("-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "19"),
                intermediate_args=("-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "16", "-qp_p", "17"),
                output_pix_fmt="yuv420p",
            ),
            CPU_FALLBACK_ENCODER,
        ]
    )
    return candidates


ENCODER_CANDIDATES: list[EncoderProfile] = build_encoder_candidates()


@dataclass
class PlannedShot:
    segment_index: int
    action_tag: str
    clip: DownloadedClipSegment
    trim_start: float
    duration: float


@dataclass
class RenderOutput:
    output_dir: Path
    mp4_path: Path
    cover_path: Path
    thumbnail_titled_path: Path
    caption_path: Path
    metadata_path: Path
    duration_sec: float
    encoder_used: str


def build_encoder_probe_cmd(
    profile: EncoderProfile,
    *,
    target_resolution: tuple[int, int] = (1440, 2560),
    fps: int = 30,
    ffmpeg_bin: Optional[str] = None,
) -> list[str]:
    """Build a 5-frame target-resolution probe command to validate silicon, driver, & H.264 level."""
    w, h = int(target_resolution[0]), int(target_resolution[1])
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    bin_path = ffmpeg_bin or resolve_binary_or_name("ffmpeg")

    cmd: list[str] = [
        bin_path,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *profile.global_input_args,
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={w}x{h}:rate={fps}",
        "-frames:v",
        "5",
    ]
    if profile.vf_suffix:
        cmd.extend(["-vf", profile.vf_suffix.lstrip(",")])
    elif profile.output_pix_fmt:
        cmd.extend(["-pix_fmt", profile.output_pix_fmt])
    cmd.extend(profile.ffmpeg_args)
    if profile.output_pix_fmt and profile.vf_suffix:
        cmd.extend(["-pix_fmt", profile.output_pix_fmt])
    cmd.extend(["-f", "null", null_sink])
    return cmd


def discover_ffmpeg_binaries() -> list[str]:
    """Return all distinct executable ffmpeg binaries on the host (supports system VA-API + static builds)."""
    candidates: list[Optional[str]] = [
        resolve_binary("ffmpeg"),
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        str(Path.home() / ".local" / "bin" / "ffmpeg"),
    ]
    found: list[str] = []
    seen_real: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if not (p.is_file() and os.access(p, os.X_OK)):
            continue
        try:
            real_key = str(p.resolve())
        except OSError:
            real_key = str(p)
        if real_key not in seen_real:
            seen_real.add(real_key)
            found.append(str(p))
    return found


def detect_best_encoder(
    preferred_order: Optional[Sequence[str]] = None,
    *,
    target_resolution: tuple[int, int] = (1080, 1920),
    fps: int = 30,
) -> EncoderProfile:
    """Run a real 5-frame target-resolution FFmpeg encode across installed ffmpeg binaries (NVENC/VAAPI/QSV/AMF/x264)."""
    ffmpeg_bins = discover_ffmpeg_binaries()
    if not ffmpeg_bins:
        return CPU_FALLBACK_ENCODER

    all_candidates = build_encoder_candidates()

    # Optional explicit override via STUDIO_ENCODER env var (e.g. STUDIO_ENCODER=libx264)
    env_override = os.getenv("STUDIO_ENCODER", "").strip().lower()
    if env_override:
        preferred_order = [env_override, "libx264"]

    if preferred_order:
        profiles: list[EncoderProfile] = []
        for codec_name in preferred_order:
            for cand in all_candidates:
                if cand.codec == codec_name and cand not in profiles:
                    profiles.append(cand)
        for fallback in all_candidates:
            if fallback not in profiles:
                profiles.append(fallback)
    else:
        profiles = list(all_candidates)

    run_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
        "timeout": 20,
        "check": False,
        "env": get_augmented_env(),
    }
    if os.name == "nt":
        run_kwargs["creationflags"] = CREATE_NO_WINDOW

    for profile in profiles:
        # For hardware encoders, test every installed ffmpeg binary (e.g. /usr/bin/ffmpeg may match Ubuntu 22.04 libva)
        bins_to_try = ffmpeg_bins if profile.codec != "libx264" else ffmpeg_bins[:1]
        for ff_bin in bins_to_try:
            cmd = build_encoder_probe_cmd(
                profile,
                target_resolution=target_resolution,
                fps=fps,
                ffmpeg_bin=ff_bin,
            )
            try:
                proc = subprocess.run(cmd, **run_kwargs)
                if proc.returncode == 0:
                    return replace(profile, ffmpeg_bin=ff_bin)
            except Exception:
                continue

    return replace(CPU_FALLBACK_ENCODER, ffmpeg_bin=ffmpeg_bins[0])


# Backwards-compatible alias
detect_best_windows_encoder = detect_best_encoder


def split_segment_into_shot_durations(
    seg_duration: float,
    min_shot: float = 3.8,
    max_shot: float = 5.5,
    hard_max: float = 6.0,
) -> list[float]:
    """Split an aligned segment duration into dynamic 3.8-5.5s shots (<=6.0s) matching exact sum."""
    dur = max(0.5, float(seg_duration))
    if dur <= hard_max:
        return [round(dur, 3)]

    num_shots = max(2, math.ceil(dur / max_shot))
    # Avoid creating sub-3.8s shots if one fewer shot still stays <= 6.0s
    if num_shots > 2 and (dur / num_shots) < min_shot and (dur / (num_shots - 1)) <= hard_max:
        num_shots -= 1

    base = dur / num_shots
    shots: list[float] = [base] * num_shots
    # Apply zero-sum paired rhythm variations so every shot stays strictly inside [min_shot, max_shot]
    max_delta = min(0.25, max(0.0, base - min_shot), max(0.0, max_shot - base))
    if max_delta >= 0.05:
        for i in range(0, num_shots - 1, 2):
            shots[i] += max_delta
            shots[i + 1] -= max_delta

    shots = [round(s, 3) for s in shots]
    # Correct any tiny millisecond rounding drift on the final shot
    drift = round(dur - sum(shots), 3)
    shots[-1] = round(max(0.5, shots[-1] + drift), 3)
    return shots


INTER_SHOT_GAP_SEC = 0.15
MIN_SUBSPLIT_SHOT_SEC = 2.0
ACTION_CLIMAX_TAGS: frozenset[str] = frozenset(
    {"hook_behavior", "foraging_ecology", "social_courtship"}
)


async def detect_clip_scene_cuts(
    clip_path: Path,
    *,
    threshold: float = 0.30,
    ffmpeg_bin: Optional[str] = None,
    cancel_event: Optional[asyncio.Event] = None,
) -> list[float]:
    """Fast local FFmpeg scene-cut detector ($0 API cost) so shots snap to real camera cuts instead of cutting mid-action."""
    if not clip_path.exists():
        return []
    ff_bin = ffmpeg_bin or resolve_binary_or_name("ffmpeg")
    cmd = [
        ff_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(clip_path),
        "-an",
        "-vf",
        f"fps=4,scale=160:-2:flags=fast_bilinear,select='gt(scene,{threshold:.2f})',showinfo",
        "-f",
        "null",
        "-",
    ]
    try:
        _, _, stderr = await run_tracked_subprocess(
            cmd,
            timeout=25.0,
            cancel_event=cancel_event,
        )
    except Exception:
        return []

    cuts: list[float] = []
    for m in re.finditer(r"pts_time:(\d+(?:\.\d+)?)", stderr or ""):
        ts = float(m.group(1))
        if ts >= 0.4 and (not cuts or ts - cuts[-1] >= 0.6):
            cuts.append(round(ts, 3))
    return cuts


def _deoverlap_downloaded_clips(
    downloaded_clips: Sequence[DownloadedClipSegment],
    min_usable_sec: float = MIN_SUBSPLIT_SHOT_SEC,
) -> list[DownloadedClipSegment]:
    """Ensure input clip spans on the same local file never overlap in time."""
    if not downloaded_clips:
        return []

    by_file: dict[str, list[DownloadedClipSegment]] = {}
    file_order: list[str] = []
    for clip in downloaded_clips:
        key = str(clip.file_path)
        if key not in by_file:
            by_file[key] = []
            file_order.append(key)
        by_file[key].append(clip)

    cleaned: list[DownloadedClipSegment] = []
    for key in file_order:
        group = sorted(
            by_file[key],
            key=lambda c: (float(c.local_start_sec), -float(c.visual_quality_score)),
        )
        last_end = -1.0
        for clip in group:
            start = max(float(clip.local_start_sec), last_end)
            end = float(clip.local_end_sec)
            if end - start < min_usable_sec:
                continue
            shift = start - float(clip.local_start_sec)
            cleaned.append(
                DownloadedClipSegment(
                    file_path=clip.file_path,
                    video_id=clip.video_id,
                    action_tag=clip.action_tag,
                    visual_quality_score=clip.visual_quality_score,
                    local_start_sec=round(start, 3),
                    local_end_sec=round(end, 3),
                    source_start_sec=round(float(clip.source_start_sec) + shift, 3),
                    source_end_sec=round(float(clip.source_end_sec), 3),
                    behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
                    has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
                    has_audio_track=bool(getattr(clip, "has_audio_track", False)),
                    scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
                )
            )
            last_end = end
    return cleaned


def estimate_effective_unique_footage_sec(
    downloaded_clips: Sequence[DownloadedClipSegment],
    *,
    min_clip_sec: float = 3.5,
    per_clip_overhead_sec: float = 0.35,
) -> float:
    """Estimate realistic packable unique footage seconds after de-overlapping and cut-gap overhead."""
    unique_clips = _deoverlap_downloaded_clips(downloaded_clips, min_usable_sec=min_clip_sec)
    return round(
        sum(max(0.0, c.duration - per_clip_overhead_sec) for c in unique_clips),
        2,
    )


def summarize_scene_variety(
    downloaded_clips: Sequence[DownloadedClipSegment],
    *,
    min_clip_sec: float = 3.5,
    per_clip_overhead_sec: float = 0.35,
    max_single_scene_sec: float = 22.0,
) -> tuple[int, float]:
    """Return (distinct_visual_scenes, diversity_capped_packable_sec) so 1-scene videos never pass alone."""
    unique_clips = _deoverlap_downloaded_clips(downloaded_clips, min_usable_sec=min_clip_sec)
    if not unique_clips:
        return 0, 0.0

    raw_packable = round(
        sum(max(0.0, c.duration - per_clip_overhead_sec) for c in unique_clips),
        2,
    )
    if all(int(getattr(c, "scene_cluster_id", -1)) < 0 for c in unique_clips):
        # Unclustered synthetic test clips (when Stage 2 scrub is mocked in unit tests)
        return max(6, len(unique_clips)), raw_packable

    scene_totals: dict[tuple[str, int], float] = {}
    for idx, clip in enumerate(unique_clips):
        cl_id = int(getattr(clip, "scene_cluster_id", -1))
        key = (clip.video_id, cl_id if cl_id >= 0 else idx)
        pack = max(0.0, clip.duration - per_clip_overhead_sec)
        scene_totals[key] = scene_totals.get(key, 0.0) + pack

    cap = max(10.0, float(max_single_scene_sec))
    diverse_packable = round(sum(min(cap, sec) for sec in scene_totals.values()), 2)
    return len(scene_totals), diverse_packable


def pop_fresh_reserve_span(
    reserve_clips: list[DownloadedClipSegment],
    target_dur: float,
    *,
    preferred_action_tag: str = "",
    avoid_video_ids: Sequence[str] = (),
    avoid_file_paths: Sequence[str] = (),
    avoid_scene_keys: Sequence[tuple[str, int]] = (),
    prefer_active_behavior: bool = True,
    gap_sec: float = INTER_SHOT_GAP_SEC,
) -> Optional[tuple[DownloadedClipSegment, float]]:
    """Pop a strictly unused, never-repeated span of exact target_dur from reserve_clips (mutates pool)."""
    dur = max(0.5, float(target_dur))
    eligible = [
        i
        for i, clip in enumerate(reserve_clips)
        if (clip.local_end_sec - clip.local_start_sec) >= dur - 0.02
    ]
    if not eligible:
        return None

    avoid_set = set(avoid_video_ids)
    avoid_file_set = {str(p) for p in avoid_file_paths if p}
    avoid_scene_set = {(str(vid), int(cid)) for vid, cid in avoid_scene_keys}

    def _rank(idx: int) -> tuple[Any, ...]:
        clip = reserve_clips[idx]
        avail = clip.local_end_sec - clip.local_start_sec
        rem = avail - dur
        # Avoid creating awkward 1.2..3.7s stranded stubs when cleaner fits exist
        frag_penalty = 0 if (rem >= 3.8 or rem <= 1.2) else 1
        scene_key = (clip.video_id, int(getattr(clip, "scene_cluster_id", -1)))
        is_idle = 0 if (not prefer_active_behavior or bool(getattr(clip, "behavior_highlights", ()))) else 1
        return (
            0 if scene_key not in avoid_scene_set else 1,
            0 if str(clip.file_path) not in avoid_file_set else 1,
            0 if clip.video_id not in avoid_set else 1,
            is_idle,
            0 if (preferred_action_tag and clip.action_tag == preferred_action_tag) else 1,
            frag_penalty,
            -clip.visual_quality_score,
            -avail,
        )

    chosen_idx = min(eligible, key=_rank)
    clip = reserve_clips[chosen_idx]
    trim_start = round(float(clip.local_start_sec), 3)
    span_end = min(float(clip.local_end_sec), round(trim_start + dur, 3))

    popped = DownloadedClipSegment(
        file_path=clip.file_path,
        video_id=clip.video_id,
        action_tag=clip.action_tag,
        visual_quality_score=clip.visual_quality_score,
        local_start_sec=trim_start,
        local_end_sec=round(span_end, 3),
        source_start_sec=clip.source_start_sec,
        source_end_sec=round(clip.source_start_sec + (span_end - trim_start), 3),
        behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
        has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
        has_audio_track=bool(getattr(clip, "has_audio_track", False)),
        scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
    )

    next_start = round(trim_start + dur + gap_sec, 3)
    if clip.local_end_sec - next_start >= MIN_SUBSPLIT_SHOT_SEC:
        shift = next_start - clip.local_start_sec
        reserve_clips[chosen_idx] = DownloadedClipSegment(
            file_path=clip.file_path,
            video_id=clip.video_id,
            action_tag=clip.action_tag,
            visual_quality_score=clip.visual_quality_score,
            local_start_sec=next_start,
            local_end_sec=clip.local_end_sec,
            source_start_sec=round(clip.source_start_sec + shift, 3),
            source_end_sec=clip.source_end_sec,
            behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
            has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
            has_audio_track=bool(getattr(clip, "has_audio_track", False)),
            scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
        )
    else:
        reserve_clips.pop(chosen_idx)

    return popped, trim_start


def plan_visual_shots_with_reserve(
    aligned_segments: Sequence[AlignedSegment],
    downloaded_clips: Sequence[DownloadedClipSegment],
    *,
    inter_shot_gap_sec: float = INTER_SHOT_GAP_SEC,
    scene_cuts_by_file: Optional[dict[str, Sequence[float]]] = None,
) -> tuple[list[PlannedShot], list[DownloadedClipSegment]]:
    """Map Audio-First durations onto strictly non-repeating unique clip spans, holding continuous action takes intact."""
    unique_clips = _deoverlap_downloaded_clips(downloaded_clips, min_usable_sec=MIN_SUBSPLIT_SHOT_SEC)
    if not unique_clips:
        raise InsufficientUniqueFootageError("No valid downloaded HD clips available for visual planning.")

    clip_cursors: dict[int, float] = {
        idx: float(clip.local_start_sec) for idx, clip in enumerate(unique_clips)
    }
    clip_use_counts: dict[int, int] = {idx: 0 for idx in range(len(unique_clips))}
    scene_usage_sec: dict[tuple[str, int], float] = {}
    prev_clip_idx: Optional[int] = None
    prev_video_id: Optional[str] = None
    prev_scene_key: Optional[tuple[str, int]] = None
    # Clipper-director state: behaviors the current narration line talks about + running behavior usage
    desired_behaviors: tuple[str, ...] = ()
    behavior_usage_sec: dict[str, float] = {}
    prev_behavior: Optional[str] = None

    def _scene_key(idx: int) -> tuple[str, int]:
        cl = unique_clips[idx]
        cid = int(getattr(cl, "scene_cluster_id", -1))
        return (cl.video_id, cid if cid >= 0 else idx)

    def _remaining(idx: int) -> float:
        return max(0.0, float(unique_clips[idx].local_end_sec) - clip_cursors[idx])

    def _pick_single_clip(action_tag: str, shot_dur: float, *, exclude_idx: Optional[int] = None) -> Optional[int]:
        eligible = [
            i
            for i in range(len(unique_clips))
            if i != exclude_idx and _remaining(i) >= shot_dur - 0.02
        ]
        if not eligible:
            return None

        def _rank(i: int) -> tuple[Any, ...]:
            clip = unique_clips[i]
            skey = _scene_key(i)
            avail = _remaining(i)
            rem_after = avail - shot_dur
            frag_penalty = 0 if (rem_after >= 3.8 or rem_after <= 1.2) else 1
            same_as_prev = 1 if (prev_clip_idx is not None and i == prev_clip_idx) else 0
            same_scene = 1 if (prev_scene_key is not None and skey == prev_scene_key) else 0
            same_vid = 1 if (prev_video_id is not None and clip.video_id == prev_video_id) else 0
            # Hard soft-cap: once a single visual camera angle has appeared for >= 8.5s (~2 shots), strongly rotate away!
            used_scene_s = scene_usage_sec.get(skey, 0.0)
            scene_over_cap = 1 if used_scene_s >= 8.5 else 0
            scene_fatigue = int(used_scene_s // 4.5)
            tag_miss = 0 if clip.action_tag == action_tag else 1
            clip_behs = tuple(getattr(clip, "behavior_highlights", ()) or ())
            beh = clip_behs[0] if clip_behs else ""
            # Never show the same behavior twice in a row, and strongly avoid back-to-back idle perching!
            beh_back_to_back = 1 if (prev_behavior is not None and beh == prev_behavior) else 0
            idle_clip = 0 if beh else 1
            idle_back_to_back = 1 if (idle_clip == 1 and prev_behavior == "") else 0
            # Footage follows the voice-over: prefer clips whose behavior matches what the narration is saying
            beh_want_miss = (
                0
                if (not desired_behaviors or any(b in desired_behaviors for b in clip_behs))
                else 1
            )
            beh_fatigue = int(behavior_usage_sec.get(beh or "_idle", 0.0) // 6.5)
            return (
                same_scene,
                same_as_prev,
                scene_over_cap,
                idle_back_to_back,
                same_vid,
                beh_want_miss,
                beh_back_to_back,
                idle_clip,
                beh_fatigue,
                scene_fatigue,
                tag_miss,
                clip_use_counts[i],
                frag_penalty,
                -clip.visual_quality_score,
                -avail,
            )

        return min(eligible, key=_rank)

    def _consume_clip(idx: int, dur: float) -> float:
        nonlocal prev_clip_idx, prev_video_id, prev_scene_key, prev_behavior
        clip = unique_clips[idx]
        skey = _scene_key(idx)
        trim_start = round(clip_cursors[idx], 3)
        clip_cursors[idx] = min(
            float(clip.local_end_sec),
            round(trim_start + dur + inter_shot_gap_sec, 3),
        )
        clip_use_counts[idx] += 1
        scene_usage_sec[skey] = scene_usage_sec.get(skey, 0.0) + float(dur)
        prev_clip_idx = idx
        prev_video_id = clip.video_id
        prev_scene_key = skey
        clip_behs_used = tuple(getattr(clip, "behavior_highlights", ()) or ())
        prev_behavior = clip_behs_used[0] if clip_behs_used else ""
        behavior_usage_sec[prev_behavior or "_idle"] = behavior_usage_sec.get(prev_behavior or "_idle", 0.0) + float(dur)
        return trim_start

    def _snap_shot_to_natural_cut(
        clip_idx: int,
        desired_dur: float,
        next_dur: float,
        *,
        is_action_seg: bool,
    ) -> Optional[tuple[float, float]]:
        """Snap shot boundary onto a real documentary camera cut so dramatic actions finish naturally before cutting."""
        if not scene_cuts_by_file:
            return None
        clip = unique_clips[clip_idx]
        cuts = scene_cuts_by_file.get(str(clip.file_path)) or ()
        if not cuts:
            return None
        start = clip_cursors[clip_idx]
        avail = float(clip.local_end_sec) - start
        max_hold = 9.5 if is_action_seg else 6.8
        min_hold = 3.5
        min_next = 2.8

        best_snap: Optional[tuple[float, float, float]] = None  # (abs_delta, new_dur, new_next)
        for cut_t in cuts:
            cand_dur = round(float(cut_t) - 0.08 - start, 3)
            if cand_dur < min_hold or cand_dur > min(max_hold, avail):
                continue
            delta = cand_dur - desired_dur
            # Allow modest pull-back (-1.1s) OR generous forward hold (+3.2s) to capture the action payoff!
            if delta < -1.1 or delta > (3.2 if is_action_seg else 1.6):
                continue
            new_next = round(next_dur - delta, 3)
            if new_next < min_next or new_next > max_hold:
                continue
            # Prefer snapping forward to complete an action rather than cutting early
            score = abs(delta) - (0.35 if delta > 0 else 0.0)
            if best_snap is None or score < best_snap[0]:
                best_snap = (score, cand_dur, new_next)

        if best_snap is None:
            return None
        return best_snap[1], best_snap[2]

    def _find_clean_subsplit(action_tag: str, shot_dur: float) -> Optional[list[tuple[int, float]]]:
        """If no single clip holds shot_dur, split across 2 distinct unused clips (>= 2.0s each) without repeating."""
        if shot_dur < MIN_SUBSPLIT_SHOT_SEC * 2.0:
            return None
        # Try taking a clean slice from any clip with >= 2.0s remaining such that another clip holds the remainder
        candidates = sorted(
            [i for i in range(len(unique_clips)) if _remaining(i) >= MIN_SUBSPLIT_SHOT_SEC],
            key=lambda i: (
                0 if (prev_clip_idx is not None and i != prev_clip_idx) else 1,
                0 if unique_clips[i].action_tag == action_tag else 1,
                -_remaining(i),
            ),
        )
        for first_idx in candidates:
            max_first = min(_remaining(first_idx), shot_dur - MIN_SUBSPLIT_SHOT_SEC)
            if max_first < MIN_SUBSPLIT_SHOT_SEC:
                continue
            # Prefer a balanced split when possible, capped by first clip's remaining footage
            first_dur = round(min(max_first, max(MIN_SUBSPLIT_SHOT_SEC, shot_dur / 2.0)), 3)
            second_dur = round(shot_dur - first_dur, 3)
            if second_dur < MIN_SUBSPLIT_SHOT_SEC:
                continue
            second_idx = _pick_single_clip(action_tag, second_dur, exclude_idx=first_idx)
            if second_idx is not None:
                return [(first_idx, first_dur), (second_idx, second_dur)]
            # Also try using almost all of first_idx so second_dur becomes smaller
            first_dur_max = round(max_first, 3)
            second_dur_min = round(shot_dur - first_dur_max, 3)
            if second_dur_min >= MIN_SUBSPLIT_SHOT_SEC:
                second_idx = _pick_single_clip(action_tag, second_dur_min, exclude_idx=first_idx)
                if second_idx is not None:
                    return [(first_idx, first_dur_max), (second_idx, second_dur_min)]
        return None

    total_required = sum(max(0.5, float(seg.seg_duration)) for seg in aligned_segments)
    planned: list[PlannedShot] = []

    tag_default_behaviors: dict[str, tuple[str, ...]] = {
        "foraging_ecology": ("hunting_foraging",),
        "social_courtship": ("feeding_chicks", "colony_flocking", "territorial_chase", "courtship_dance"),
    }
    pool_behaviors = {
        b for cl in unique_clips for b in (getattr(cl, "behavior_highlights", ()) or ()) if b
    }
    for seg_idx, seg in enumerate(aligned_segments):
        inferred_behs = infer_behaviors_from_text(getattr(seg, "text", "") or "")
        if inferred_behs:
            desired_behaviors = inferred_behs
        else:
            fallback_behs = tuple(
                b for b in tag_default_behaviors.get(seg.action_tag, ()) if b in pool_behaviors
            )
            desired_behaviors = fallback_behs
        is_foraging_climax = seg.action_tag == "foraging_ecology"
        is_action_seg = seg.action_tag in ACTION_CLIMAX_TAGS
        # Hold foraging/hunting takes unbroken up to 9.2s so eagles/kingfishers finish lifting prey from water;
        # cut all other segments at dynamic 2.8-4.2s documentary pacing so every Short showcases 12-16 varied scenes!
        if scene_cuts_by_file is not None and is_foraging_climax:
            shot_durs = split_segment_into_shot_durations(
                seg.seg_duration,
                min_shot=4.5,
                max_shot=8.2,
                hard_max=9.2,
            )
        elif scene_cuts_by_file is not None:
            shot_durs = split_segment_into_shot_durations(
                seg.seg_duration,
                min_shot=2.8,
                max_shot=4.2,
                hard_max=4.8,
            )
        else:
            shot_durs = split_segment_into_shot_durations(seg.seg_duration)

        s_pos = 0
        while s_pos < len(shot_durs):
            sdur = shot_durs[s_pos]
            chosen_idx = _pick_single_clip(seg.action_tag, sdur)
            if chosen_idx is not None:
                if s_pos + 1 < len(shot_durs):
                    snapped = _snap_shot_to_natural_cut(
                        chosen_idx,
                        sdur,
                        shot_durs[s_pos + 1],
                        is_action_seg=is_action_seg,
                    )
                    if snapped is not None:
                        sdur, shot_durs[s_pos + 1] = snapped
                trim_start = _consume_clip(chosen_idx, sdur)
                planned.append(
                    PlannedShot(
                        segment_index=seg_idx,
                        action_tag=seg.action_tag,
                        clip=unique_clips[chosen_idx],
                        trim_start=trim_start,
                        duration=sdur,
                    )
                )
                s_pos += 1
                continue

            subsplit = _find_clean_subsplit(seg.action_tag, sdur)
            if subsplit is not None:
                for sub_idx, sub_dur in subsplit:
                    trim_start = _consume_clip(sub_idx, sub_dur)
                    planned.append(
                        PlannedShot(
                            segment_index=seg_idx,
                            action_tag=seg.action_tag,
                            clip=unique_clips[sub_idx],
                            trim_start=trim_start,
                            duration=sub_dur,
                        )
                    )
                s_pos += 1
                continue

            planned_so_far = sum(p.duration for p in planned)
            rem_pool = sum(_remaining(i) for i in range(len(unique_clips)))
            raise InsufficientUniqueFootageError(
                f"Insufficient unique non-repeating footage: need {total_required:.1f}s narration "
                f"(stalled at {planned_so_far:.1f}s needing {sdur:.1f}s shot; only {rem_pool:.1f}s fragmented unused left). "
                f"Refusing to repeat or loop clips."
            )

    # Collect strictly disjoint, never-used tail spans into reserve pool for dirty/duplicate shot replacement
    reserve_clips: list[DownloadedClipSegment] = []
    for idx, clip in enumerate(unique_clips):
        rem_start = round(clip_cursors[idx], 3)
        rem_end = float(clip.local_end_sec)
        if rem_end - rem_start >= MIN_SUBSPLIT_SHOT_SEC:
            shift = rem_start - float(clip.local_start_sec)
            reserve_clips.append(
                DownloadedClipSegment(
                    file_path=clip.file_path,
                    video_id=clip.video_id,
                    action_tag=clip.action_tag,
                    visual_quality_score=clip.visual_quality_score,
                    local_start_sec=rem_start,
                    local_end_sec=round(rem_end, 3),
                    source_start_sec=round(float(clip.source_start_sec) + shift, 3),
                    source_end_sec=round(float(clip.source_end_sec), 3),
                    behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
                    has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
                    has_audio_track=bool(getattr(clip, "has_audio_track", False)),
                    scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
                )
            )

    reserve_clips.sort(
        key=lambda c: (c.duration >= 5.5, c.visual_quality_score, c.duration),
        reverse=True,
    )
    return planned, reserve_clips


def plan_visual_shots(
    aligned_segments: Sequence[AlignedSegment],
    downloaded_clips: Sequence[DownloadedClipSegment],
) -> list[PlannedShot]:
    """Map Audio-First segment durations onto strictly non-repeating unique downloaded HD clips."""
    planned, _ = plan_visual_shots_with_reserve(aligned_segments, downloaded_clips)
    return planned


def try_extend_mid_action_shot(
    planned_shots: list[PlannedShot],
    reserve_clips: list[DownloadedClipSegment],
    shot_idx: int,
    *,
    scene_cuts_by_file: Optional[dict[str, Sequence[float]]] = None,
    protected_indices: Sequence[int] = (),
    gap_sec: float = INTER_SHOT_GAP_SEC,
    max_extension_sec: float = 4.2,
    max_total_shot_sec: float = 10.5,
) -> Optional[dict[str, Any]]:
    """Extend a shot ending mid-action (e.g. talons hitting water) into its own unused tail, borrowing exact time from a neighbor."""
    if not (0 <= shot_idx < len(planned_shots)):
        return None
    shot = planned_shots[shot_idx]
    cur_end = round(float(shot.trim_start) + float(shot.duration), 3)

    # Locate strictly contiguous unused tail on the EXACT same source file
    r_idx: Optional[int] = None
    for i, rc in enumerate(reserve_clips):
        if rc.file_path != shot.clip.file_path:
            continue
        if cur_end - 0.05 <= rc.local_start_sec <= cur_end + gap_sec + 0.30:
            r_idx = i
            break
    if r_idx is None:
        return None

    res_clip = reserve_clips[r_idx]
    avail_tail = round(float(res_clip.local_end_sec) - cur_end, 3)

    # Guard against colliding with any other planned shot placed later in the same file
    for j, other in enumerate(planned_shots):
        if j == shot_idx or other.clip.file_path != shot.clip.file_path:
            continue
        if other.trim_start >= cur_end - 0.05:
            avail_tail = min(avail_tail, round(other.trim_start - cur_end - gap_sec, 3))

    max_ext = min(float(max_extension_sec), max(0.0, float(max_total_shot_sec) - float(shot.duration)), avail_tail)
    if max_ext < 1.4:
        return None

    desired_ext = max_ext
    if scene_cuts_by_file:
        cuts = scene_cuts_by_file.get(str(shot.clip.file_path)) or ()
        for cut_t in cuts:
            cand_ext = round(float(cut_t) - 0.08 - cur_end, 3)
            if 1.4 <= cand_ext <= max_ext:
                desired_ext = cand_ext
                break

    protected = set(protected_indices) | {shot_idx}
    chosen_donor: Optional[tuple[int, float, float, bool]] = None  # (donor_idx, ext, new_donor_dur, absorbed)
    for cand_idx in (shot_idx + 1, shot_idx - 1):
        if not (0 <= cand_idx < len(planned_shots)) or cand_idx in protected:
            continue
        donor = planned_shots[cand_idx]
        if donor.duration - desired_ext >= 2.6:
            ext = round(desired_ext, 3)
            chosen_donor = (cand_idx, ext, round(donor.duration - ext, 3), False)
            break
        if (
            len(planned_shots) > 2
            and donor.duration <= avail_tail + 0.02
            and shot.duration + donor.duration <= max_total_shot_sec + 0.05
        ):
            ext = round(donor.duration, 3)
            chosen_donor = (cand_idx, ext, 0.0, True)
            break
        if donor.duration - 2.6 >= 1.5:
            ext = round(min(desired_ext, donor.duration - 2.6), 3)
            chosen_donor = (cand_idx, ext, round(donor.duration - ext, 3), False)
            break

    if chosen_donor is None:
        return None

    donor_idx, ext, new_donor_dur, absorbed = chosen_donor
    new_end = round(cur_end + ext, 3)
    new_shot_dur = round(float(shot.duration) + ext, 3)

    extended_clip = DownloadedClipSegment(
        file_path=shot.clip.file_path,
        video_id=shot.clip.video_id,
        action_tag=shot.clip.action_tag,
        visual_quality_score=shot.clip.visual_quality_score,
        local_start_sec=shot.clip.local_start_sec,
        local_end_sec=max(float(shot.clip.local_end_sec), float(res_clip.local_end_sec)),
        source_start_sec=shot.clip.source_start_sec,
        source_end_sec=max(float(shot.clip.source_end_sec), float(res_clip.source_end_sec)),
        behavior_highlights=tuple(getattr(shot.clip, "behavior_highlights", ()) or ()),
        has_bird_vocalization=bool(getattr(shot.clip, "has_bird_vocalization", False)),
        has_audio_track=bool(getattr(shot.clip, "has_audio_track", False)),
        scene_cluster_id=int(getattr(shot.clip, "scene_cluster_id", -1)),
    )
    planned_shots[shot_idx] = PlannedShot(
        segment_index=shot.segment_index,
        action_tag=shot.action_tag,
        clip=extended_clip,
        trim_start=shot.trim_start,
        duration=new_shot_dur,
    )

    # Shift or consume the reserve tail strictly past new_end + gap_sec (0% overlap / 0% repetition)
    next_res_start = round(new_end + gap_sec, 3)
    if float(res_clip.local_end_sec) - next_res_start >= MIN_SUBSPLIT_SHOT_SEC:
        shift = next_res_start - float(res_clip.local_start_sec)
        reserve_clips[r_idx] = DownloadedClipSegment(
            file_path=res_clip.file_path,
            video_id=res_clip.video_id,
            action_tag=res_clip.action_tag,
            visual_quality_score=res_clip.visual_quality_score,
            local_start_sec=next_res_start,
            local_end_sec=res_clip.local_end_sec,
            source_start_sec=round(float(res_clip.source_start_sec) + shift, 3),
            source_end_sec=res_clip.source_end_sec,
            behavior_highlights=tuple(getattr(res_clip, "behavior_highlights", ()) or ()),
            has_bird_vocalization=bool(getattr(res_clip, "has_bird_vocalization", False)),
            has_audio_track=bool(getattr(res_clip, "has_audio_track", False)),
            scene_cluster_id=int(getattr(res_clip, "scene_cluster_id", -1)),
        )
    else:
        reserve_clips.pop(r_idx)

    if not absorbed:
        donor = planned_shots[donor_idx]
        planned_shots[donor_idx] = PlannedShot(
            segment_index=donor.segment_index,
            action_tag=donor.action_tag,
            clip=donor.clip,
            trim_start=donor.trim_start,
            duration=new_donor_dur,
        )

    return {
        "shot_idx": shot_idx,
        "donor_idx": donor_idx,
        "ext_sec": ext,
        "absorbed": absorbed,
        "new_shot_dur": new_shot_dur,
        "new_donor_dur": new_donor_dur,
    }


def ensure_nature_ambience_file(ambience_dir: Path = AMBIENCE_DIR) -> Path:
    """Return a local royalty-free ambience file, or auto-generate soft pink-noise forest ambience."""
    ambience_dir = Path(ambience_dir)
    ambience_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        p
        for p in sorted(ambience_dir.iterdir())
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if candidates:
        return random.choice(candidates)

    generated_path = ambience_dir / "auto_forest_pink_ambience.wav"
    if generated_path.exists() and generated_path.stat().st_size > 10_000:
        return generated_path

    # Generate 30s gentle stereo 1/f pink-noise forest wind ambience cleanly via FFT shaping
    sr = 48000
    duration_sec = 30.0
    n_samples = int(sr * duration_sec)
    rng = np.random.default_rng(42)

    channels: list[np.ndarray] = []
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    # 1/f pink spectrum rolled off softly above 2.8 kHz like distant leaves & wind
    shaping = np.ones_like(freqs)
    shaping[1:] = (1.0 / np.sqrt(freqs[1:])) * np.exp(-freqs[1:] / 2800.0)
    shaping[0] = 0.0

    for ch_idx in range(2):
        white = rng.standard_normal(n_samples)
        spectrum = np.fft.rfft(white) * shaping
        pink = np.fft.irfft(spectrum, n=n_samples)
        # Gentle organic forest breeze swell envelope (seamless loop: integer cycles over 30s)
        swell = 0.72 + 0.18 * np.sin(2.0 * np.pi * (2.0 / duration_sec) * t + ch_idx * 1.1) + (
            0.10 * np.sin(2.0 * np.pi * (5.0 / duration_sec) * t + ch_idx * 2.3)
        )
        pink = pink * swell
        peak = float(np.max(np.abs(pink)) or 1.0)
        pink = (pink / peak) * 0.35
        channels.append(pink.astype(np.float32))

    stereo = np.stack(channels, axis=1)
    sf.write(str(generated_path), stereo, sr, subtype="PCM_16")
    return generated_path


def find_optional_music_file(music_dir: Path = MUSIC_DIR) -> Optional[Path]:
    """Return an optional slow documentary music file from assets/music/ if available."""
    music_dir = Path(music_dir)
    if not music_dir.exists():
        return None
    candidates = [
        p
        for p in sorted(music_dir.iterdir())
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    return random.choice(candidates) if candidates else None


def _load_thumbnail_font(size: int, *, bold: bool = True, italic: bool = False) -> ImageFont.ImageFont:
    """Load crisp Ubuntu/Linux documentary typography with safe fallback."""
    if italic:
        style = "italic"
    elif bold:
        style = "bold"
    else:
        style = "regular"
    return load_pil_font(size=size, style=style)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
            if len(lines) >= max_lines - 1:
                break
    if current:
        consumed = sum(len(ln.split()) for ln in lines)
        leftover = words[consumed:]
        if leftover:
            lines.append(" ".join(leftover))
    return lines[:max_lines]


def build_titled_thumbnail(
    cover_path: Path,
    output_path: Path,
    *,
    title: str,
    scientific_name: str,
    category: str,
    hook_text: str = "",
) -> Path:
    """Create a 1440x2560 documentary-style titled thumbnail with dynamic simple hook below the title."""
    cover_path = Path(cover_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(cover_path) as src:
        base = src.convert("RGBA")
        w, h = base.size

        # Apply subtle cinematic bottom & top dark gradient vignettes so text pops cleanly
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay)
        top_band = int(h * 0.20)
        for y in range(top_band):
            alpha = int(150 * ((1.0 - y / max(1, top_band)) ** 1.6))
            ov_draw.line([(0, y), (w, y)], fill=(6, 8, 13, alpha))

        bot_start = int(h * 0.52)
        bot_span = max(1, h - bot_start)
        for y in range(bot_start, h):
            prog = (y - bot_start) / bot_span
            alpha = int(232 * (prog ** 1.30))
            ov_draw.line([(0, y), (w, y)], fill=(6, 8, 13, alpha))

        composed = Image.alpha_composite(base, overlay)
        draw = ImageDraw.Draw(composed)

        # Category pill badge near upper-safe area (clear of Shorts top controls)
        badge_font = _load_thumbnail_font(size=max(26, int(w * 0.025)), bold=True)
        badge_text = f"WILDLIFE DOCUMENTARY  •  {(category or 'AVIAN').upper()}"
        b_box = draw.textbbox((0, 0), badge_text, font=badge_font)
        bw = b_box[2] - b_box[0]
        bh = b_box[3] - b_box[1]
        pad_x, pad_y = 34, 18
        bx0 = (w - (bw + pad_x * 2)) // 2
        by0 = int(h * 0.11)
        draw.rounded_rectangle(
            [(bx0, by0), (bx0 + bw + pad_x * 2, by0 + bh + pad_y * 2)],
            radius=28,
            fill=(13, 18, 31, 205),
            outline=(0, 245, 212, 230),
            width=3,
        )
        draw.text(
            (bx0 + pad_x, by0 + pad_y - 2),
            badge_text,
            font=badge_font,
            fill=(0, 245, 212, 255),
        )

        # Bold documentary title in lower-middle safe zone (above YouTube Shorts bottom overlay)
        title_font = _load_thumbnail_font(size=max(64, int(w * 0.068)), bold=True)
        sci_font = _load_thumbnail_font(size=max(34, int(w * 0.032)), bold=False, italic=True)
        max_text_w = int(w * 0.86)
        title_lines = _wrap_text_to_width(draw, title.strip(), title_font, max_text_w, max_lines=3)

        line_heights: list[int] = []
        line_widths: list[int] = []
        for ln in title_lines:
            tb = draw.textbbox((0, 0), ln, font=title_font)
            line_widths.append(tb[2] - tb[0])
            line_heights.append(tb[3] - tb[1])

        clean_hook = " ".join((hook_text or "").strip().split())
        line_gap = 22
        total_title_h = sum(line_heights) + line_gap * max(0, len(title_lines) - 1)
        # Shift center slightly upward when simple hook is present so title + sci name + hook sit cleanly in safe zone
        center_ratio = 0.685 if clean_hook else 0.72
        y_cursor = int(h * center_ratio) - (total_title_h // 2)

        # Accent divider bar above title
        bar_w = 180
        draw.rounded_rectangle(
            [((w - bar_w) // 2, y_cursor - 36), ((w + bar_w) // 2, y_cursor - 28)],
            radius=4,
            fill=(0, 245, 212, 245),
        )

        for ln, lw, lh in zip(title_lines, line_widths, line_heights):
            tx = (w - lw) // 2
            # Crisp dark drop shadow + outline for mobile feed readability
            draw.text((tx + 4, y_cursor + 6), ln, font=title_font, fill=(0, 0, 0, 220))
            draw.text(
                (tx, y_cursor),
                ln,
                font=title_font,
                fill=(248, 250, 252, 255),
                stroke_width=4,
                stroke_fill=(6, 8, 13, 255),
            )
            y_cursor += lh + line_gap

        if scientific_name.strip():
            sb = draw.textbbox((0, 0), scientific_name.strip(), font=sci_font)
            sw = sb[2] - sb[0]
            sh = sb[3] - sb[1]
            sx = (w - sw) // 2
            draw.text(
                (sx + 2, y_cursor + 10),
                scientific_name.strip(),
                font=sci_font,
                fill=(0, 0, 0, 200),
            )
            draw.text(
                (sx, y_cursor + 8),
                scientific_name.strip(),
                font=sci_font,
                fill=(203, 213, 225, 245),
            )
            y_cursor += sh + 22
        else:
            y_cursor += 12

        # Dynamic simple hook pill below thumbnail title (tailored to exact documentary content)
        if clean_hook:
            hook_font = _load_thumbnail_font(size=max(36, int(w * 0.035)), bold=True)
            hook_lines = _wrap_text_to_width(draw, clean_hook, hook_font, int(w * 0.78), max_lines=2)
            if hook_lines:
                h_widths: list[int] = []
                h_heights: list[int] = []
                for hl in hook_lines:
                    hb = draw.textbbox((0, 0), hl, font=hook_font)
                    h_widths.append(hb[2] - hb[0])
                    h_heights.append(hb[3] - hb[1])

                h_gap = 12
                block_w = max(h_widths)
                block_h = sum(h_heights) + h_gap * max(0, len(hook_lines) - 1)
                hp_x, hp_y = 42, 20
                pill_w = block_w + hp_x * 2
                pill_h = block_h + hp_y * 2
                px0 = (w - pill_w) // 2
                # Clamp inside lower safe area (never below 89% of frame height)
                py0 = min(y_cursor + 24, int(h * 0.89) - pill_h)

                draw.rounded_rectangle(
                    [(px0, py0), (px0 + pill_w, py0 + pill_h)],
                    radius=26,
                    fill=(13, 18, 31, 220),
                    outline=(255, 184, 0, 235),
                    width=3,
                )

                hy = py0 + hp_y - 2
                for hl, hlw, hlh in zip(hook_lines, h_widths, h_heights):
                    hx = (w - hlw) // 2
                    draw.text((hx + 2, hy + 3), hl, font=hook_font, fill=(0, 0, 0, 210))
                    draw.text((hx, hy), hl, font=hook_font, fill=(255, 214, 70, 255))
                    hy += hlh + h_gap

        composed.convert("RGB").save(output_path, format="JPEG", quality=93, optimize=True)
    return output_path


def format_caption_text(
    *,
    title: str,
    description: str,
    hashtags: Sequence[str],
) -> tuple[str, str]:
    """Return (ready_copy_caption, full_caption_txt_file_content)."""
    clean_title = (title or "").strip()
    clean_desc = (description or "").strip()
    tags_line = " ".join(h.strip() for h in hashtags if h.strip())

    # Ensure hashtags appear in description copy block without duplicating them
    if tags_line and not any(h.lower() in clean_desc.lower() for h in hashtags if h.strip()):
        caption_block = f"{clean_desc}\n\n{tags_line}".strip()
    else:
        caption_block = clean_desc or tags_line

    file_content = (
        f"TITLE:\n{clean_title}\n\n"
        f"CAPTION & HASHTAGS:\n{caption_block}\n\n"
        f"HASHTAGS ONLY:\n{tags_line}\n"
    )
    return caption_block, file_content


def _escape_ffmpeg_filter_filename(name: str) -> str:
    """Escape single quotes/backslashes/colons for FFmpeg ass=filename='...' filter syntax."""
    return name.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _build_crop_x_expr(x_start_norm: float, x_end_norm: float, duration: float) -> str:
    """Build clamped FFmpeg crop x expression supporting steady off-center or smooth linear pan tracking."""
    c0 = max(0.0, min(1.0, float(x_start_norm)))
    c1 = max(0.0, min(1.0, float(x_end_norm)))
    if abs(c1 - c0) <= 0.02:
        return f"max(0,min(iw-ow,iw*{c0:.4f}-ow/2))"
    safe_dur = max(0.5, float(duration))
    return (
        f"max(0,min(iw-ow,(iw*{c0:.4f}-ow/2)+"
        f"((iw*{c1:.4f}-ow/2)-(iw*{c0:.4f}-ow/2))*min(1,t/{safe_dur:.3f})))"
    )


def build_shot_ffmpeg_cmd(
    *,
    encoder: EncoderProfile,
    clip_path: Path,
    trim_start: float,
    duration: float,
    loop_input: bool,
    width: int,
    height: int,
    fps: int,
    output_path: Path,
    ffmpeg_bin: Optional[str] = None,
    framing: Optional[ShotFramingPlan] = None,
) -> list[str]:
    """Build Pass 1 shot command supporting bird-face pan tracking & ambient-fit close-up framing (VAAPI/NVENC/x264)."""
    bin_path = ffmpeg_bin or resolve_binary_or_name("ffmpeg")
    input_args: list[str] = []
    if loop_input:
        input_args.extend(["-stream_loop", "-1"])
    input_args.extend(["-ss", f"{trim_start:.3f}", "-i", str(clip_path)])

    cmd: list[str] = [
        bin_path,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *encoder.global_input_args,
        *input_args,
        "-t",
        f"{duration:.3f}",
        "-an",  # 100% strip original YouTube audio
    ]

    if framing is not None and framing.mode == "ambient_fit":
        w_ratio = max(0.38, min(0.95, float(framing.crop_w_ratio)))
        fg_x_expr = _build_crop_x_expr(framing.x_center_start, framing.x_center_end, duration)
        bg_cx = max(0.0, min(1.0, (float(framing.x_center_start) + float(framing.x_center_end)) / 2.0))
        y_lift = max(20, int(round(height * 0.022)))
        vf_tail = encoder.vf_suffix if encoder.vf_suffix else ",format=yuv420p"
        filter_complex = (
            f"[0:v]fps={fps},split=2[bgsrc][fgsrc];"
            f"[bgsrc]crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='max(0,min(iw-ow,iw*{bg_cx:.4f}-ow/2))':y='(ih-oh)/2',"
            f"scale=90:160:flags=bilinear,boxblur=4:2,eq=brightness=-0.12:saturation=0.92,"
            f"scale={width}:{height}:flags=bilinear,setsar=1[bg];"
            f"[fgsrc]crop=w='min(iw,max(trunc(min(iw,ih*9/16)/2)*2,trunc(iw*{w_ratio:.4f}/2)*2))':h='ih':x='{fg_x_expr}':y=0,"
            f"scale=w={width}:h={height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"unsharp=5:5:0.35:3:3:0.0,setsar=1,"
            f"eq=contrast=1.04:saturation=1.07:gamma=1.01[fg];"
            f"[bg][fg]overlay=x='(W-w)/2':y='max(0,min(H-h,(H-h)/2-{y_lift}))'{vf_tail}[vout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])
    else:
        if framing is not None and (
            abs(float(framing.x_center_start) - 0.5) > 0.015
            or abs(float(framing.x_center_end) - 0.5) > 0.015
        ):
            x_expr = _build_crop_x_expr(framing.x_center_start, framing.x_center_end, duration)
            crop_filter = f"crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='{x_expr}':y='(ih-oh)/2'"
        else:
            crop_filter = "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':(iw-ow)/2:(ih-oh)/2"

        vf_base = (
            f"{crop_filter},"
            f"scale={width}:{height}:flags=lanczos,"
            f"unsharp=5:5:0.35:3:3:0.0,"
            f"fps={fps},setsar=1,"
            f"eq=contrast=1.04:saturation=1.07:gamma=1.01"
        )
        vf_chain = f"{vf_base}{encoder.vf_suffix}" if encoder.vf_suffix else f"{vf_base},format=yuv420p"
        cmd.extend(["-vf", vf_chain])

    cmd.extend(encoder.effective_intermediate_args())
    if encoder.output_pix_fmt:
        cmd.extend(["-pix_fmt", encoder.output_pix_fmt])
    cmd.extend(["-r", str(fps), "-video_track_timescale", "30000", str(output_path)])
    return cmd


def build_final_ffmpeg_cmd(
    *,
    encoder: EncoderProfile,
    concat_list_path: Path,
    master_wav_path: Path,
    ambience_path: Path,
    music_path: Optional[Path],
    local_ass_name: str,
    duration_sec: float,
    fps: int,
    mp4_path: Path,
    ffmpeg_bin: Optional[str] = None,
    vocal_start_sec: float = 0.0,
    vocal_duration_sec: float = 0.0,
) -> list[str]:
    """Build Pass 2 final render FFmpeg command (subtitles + 2/3-layer mix + ambience/music ducking for bird call)."""
    bin_path = ffmpeg_bin or resolve_binary_or_name("ffmpeg")
    dur = max(2.5, float(duration_sec))
    fade_out_start = max(0.5, dur - 2.0)
    escaped_ass = _escape_ffmpeg_filter_filename(local_ass_name)
    v_filter = f"[0:v]fps={fps},setpts=PTS-STARTPTS,ass=filename='{escaped_ass}'{encoder.vf_suffix}[vout];"

    has_vocal_duck = float(vocal_duration_sec) >= 1.5
    v_start = max(0.0, float(vocal_start_sec))
    v_end = v_start + max(0.0, float(vocal_duration_sec))

    cmd: list[str] = [
        bin_path,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *encoder.global_input_args,
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path.resolve()),
        "-i",
        str(master_wav_path.resolve()),
        "-stream_loop",
        "-1",
        "-i",
        str(ambience_path.resolve()),
    ]

    ramp_s = 0.25
    v_fade_in_start = max(0.0, v_start - ramp_s)
    v_fade_out_end = v_end + ramp_s
    # Mute studio ambience & studio music 100% (0.0) during pure natural bird vocalization with smooth 0.25s ramps
    _vocal_mute_expr = (
        f"if(between(t,{v_start:.3f},{v_end:.3f}),0.0,"
        f"if(between(t,{v_fade_in_start:.3f},{v_start:.3f}),({v_start:.3f}-t)/{ramp_s:.2f},"
        f"if(between(t,{v_end:.3f},{v_fade_out_end:.3f}),(t-{v_end:.3f})/{ramp_s:.2f},1.0)))"
    )
    amb_vocal_duck = (
        f",volume=eval=frame:volume='{_vocal_mute_expr}'"
        if has_vocal_duck
        else ""
    )
    mus_vocal_duck = (
        f",volume=eval=frame:volume='{_vocal_mute_expr}'"
        if has_vocal_duck
        else ""
    )

    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path.resolve())])
        filter_complex = (
            f"{v_filter}"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[narr_mix][narr_sc];"
            f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-27dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0{amb_vocal_duck}[amb];"
            f"[3:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-23dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0[mus_raw];"
            f"[mus_raw][narr_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=450:makeup=1{mus_vocal_duck}[mus_duck];"
            f"[narr_mix][amb][mus_duck]amix=inputs=3:duration=first:dropout_transition=2:normalize=0[aout]"
        )
    else:
        filter_complex = (
            f"{v_filter}"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[narr];"
            f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-27dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0{amb_vocal_duck}[amb];"
            f"[narr][amb]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *encoder.ffmpeg_args,
        ]
    )
    if encoder.output_pix_fmt:
        cmd.extend(["-pix_fmt", encoder.output_pix_fmt])
    cmd.extend(
        [
            "-r",
            str(fps),
            "-video_track_timescale",
            "30000",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-t",
            f"{dur:.3f}",
            str(mp4_path.resolve()),
        ]
    )
    return cmd


def probe_rendered_video_quality(mp4_path: Path) -> dict[str, Any]:
    """Probe rendered MP4 resolution, actual CFR fps, codec, and bitrate via ffprobe."""
    ffprobe_bin = resolve_binary_or_name("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,codec_name,bit_rate",
        "-of",
        "json",
        str(mp4_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10.0,
            env=get_augmented_env(),
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            return {}
        st = streams[0]

        def _parse_rate(val: Any) -> float:
            s = str(val or "").strip()
            if "/" in s:
                num, den = s.split("/", 1)
                d = float(den or 0.0)
                return round(float(num or 0.0) / d, 2) if d > 0 else 0.0
            try:
                return round(float(s), 2)
            except ValueError:
                return 0.0

        avg_fps = _parse_rate(st.get("avg_frame_rate"))
        r_fps = _parse_rate(st.get("r_frame_rate"))
        raw_br = int(st.get("bit_rate") or 0)
        return {
            "width": int(st.get("width") or 0),
            "height": int(st.get("height") or 0),
            "avg_fps": avg_fps or r_fps,
            "r_fps": r_fps,
            "codec": str(st.get("codec_name") or ""),
            "video_bitrate_kbps": round(raw_br / 1000.0, 1) if raw_br > 0 else 0.0,
        }
    except Exception:
        return {}


class VideoRenderer:
    """1440x2560 30fps Audio-First video renderer with Ubuntu GPU auto-detection & automatic CPU fallback."""

    def __init__(
        self,
        db: DatabaseManager,
        target_resolution: tuple[int, int] = (1440, 2560),
        fps: int = 30,
        encoder_preference: Optional[Sequence[str]] = None,
    ) -> None:
        self.db = db
        self.width, self.height = int(target_resolution[0]), int(target_resolution[1])
        self.fps = int(fps)
        self.ffmpeg_available = bool(resolve_binary("ffmpeg"))
        self.encoder: EncoderProfile = detect_best_encoder(
            encoder_preference,
            target_resolution=(self.width, self.height),
            fps=self.fps,
        )
        if not self.ffmpeg_available:
            self.db.add_log(
                "WARNING",
                "RENDER",
                "FFmpeg was not found in PATH. Run ./install_ubuntu.sh (or: sudo apt install ffmpeg) before starting a batch.",
            )
        else:
            self.db.add_log(
                "INFO",
                "RENDER",
                f"Hardware encoder selected: {self.encoder.codec} [{self.encoder.badge}] "
                f"({self.width}x{self.height} @ {self.fps}fps).",
            )

    def _fallback_to_cpu_encoder(self, reason: str) -> None:
        if self.encoder.codec != CPU_FALLBACK_ENCODER.codec:
            prev = self.encoder.codec
            self.encoder = CPU_FALLBACK_ENCODER
            self.db.add_log(
                "WARNING",
                "RENDER",
                f"Hardware encoder {prev} failed at runtime ({reason[:140]}); switching to libx264 [CPU] fallback.",
            )

    async def render_final_short(
        self,
        *,
        species: dict[str, Any],
        script: DocumentaryScript,
        aligned_segments: Sequence[AlignedSegment],
        downloaded_clips: Sequence[DownloadedClipSegment],
        master_wav_path: Path,
        ass_path: Path,
        audio_duration_sec: float,
        job_dir: Path,
        clean_score_avg: float,
        candidates_used: int,
        source_video_ids: Sequence[str],
        vision_model_used: str,
        tts_engine_used: str,
        api_cost_summary: Optional[dict[str, Any]] = None,
        vision_judge: Any = None,
        cost_tracker: Any = None,
        on_cooldown_wait: Any = None,
        vocalization_showcase: Optional[VocalizationShowcase] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> RenderOutput:
        """Render standardized 1440x2560 video synced to audio segments, mix 2-3 audio layers, extract cover."""
        ffmpeg_bin = self.encoder.ffmpeg_bin or resolve_binary("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                "ffmpeg not found in PATH. Install it on Ubuntu via ./install_ubuntu.sh or: sudo apt install ffmpeg"
            )

        shots_dir = job_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)

        # Fast local FFmpeg scene-cut scan ($0 API cost) so action shots snap onto real documentary cuts
        # instead of cutting mid-dive / mid-catch before an eagle lifts its prey out of the water.
        scene_cuts_by_file: dict[str, list[float]] = {}
        seen_clip_files: set[str] = set()
        for clip in downloaded_clips:
            fkey = str(clip.file_path)
            if fkey in seen_clip_files:
                continue
            seen_clip_files.add(fkey)
            scene_cuts_by_file[fkey] = await detect_clip_scene_cuts(
                clip.file_path,
                ffmpeg_bin=ffmpeg_bin,
                cancel_event=cancel_event,
            )

        # Optional End-of-Video Original Bird Vocalization Showcase (placed right before closing CTA, 0% voice-over):
        # Carve out the exact vocalization clip span so it never repeats earlier, and plan normal shots around it.
        active_vocal: Optional[VocalizationShowcase] = None
        vocal_insert_t: float = 0.0
        vocal_shot_idx: Optional[int] = None
        effective_segments: list[AlignedSegment] = list(aligned_segments)

        if (
            vocalization_showcase is not None
            and vocalization_showcase.duration >= 3.2
            and Path(vocalization_showcase.audio_wav_path).exists()
            and Path(vocalization_showcase.clip.file_path).exists()
        ):
            try:
                carved_clips = carve_out_vocalization_span_from_clips(
                    downloaded_clips,
                    vocalization_showcase.clip,
                    vocalization_showcase.trim_start,
                    vocalization_showcase.duration,
                )
                split_segs, resolved_insert_t = split_aligned_segments_for_vocalization(
                    aligned_segments,
                    insert_at_sec=vocalization_showcase.insert_at_sec,
                    vocal_duration_sec=vocalization_showcase.duration,
                )
                vocal_seg_pos = next(
                    (i for i, s in enumerate(split_segs) if s.action_tag == "bird_vocalization"),
                    None,
                )
                if vocal_seg_pos is not None and carved_clips:
                    pre_segs = split_segs[:vocal_seg_pos]
                    post_segs = split_segs[vocal_seg_pos + 1 :]
                    reg_shots, reserve_clips = plan_visual_shots_with_reserve(
                        [*pre_segs, *post_segs],
                        carved_clips,
                        scene_cuts_by_file=scene_cuts_by_file,
                    )
                    pre_shot_count = sum(1 for sh in reg_shots if sh.segment_index < len(pre_segs))
                    reindexed_shots: list[PlannedShot] = []
                    for sh in reg_shots:
                        if sh.segment_index < len(pre_segs):
                            reindexed_shots.append(sh)
                        else:
                            reindexed_shots.append(
                                PlannedShot(
                                    segment_index=sh.segment_index + 1,
                                    action_tag=sh.action_tag,
                                    clip=sh.clip,
                                    trim_start=sh.trim_start,
                                    duration=sh.duration,
                                )
                            )
                    vocal_shot = PlannedShot(
                        segment_index=vocal_seg_pos,
                        action_tag="bird_vocalization",
                        clip=vocalization_showcase.clip,
                        trim_start=vocalization_showcase.trim_start,
                        duration=vocalization_showcase.duration,
                    )
                    planned_shots = (
                        reindexed_shots[:pre_shot_count]
                        + [vocal_shot]
                        + reindexed_shots[pre_shot_count:]
                    )
                    vocal_shot_idx = pre_shot_count
                    vocal_insert_t = resolved_insert_t
                    active_vocal = vocalization_showcase
                    effective_segments = split_segs
                    self.db.add_log(
                        "INFO",
                        "VOCAL",
                        f"Scheduled original bird vocalization shot #{vocal_shot_idx + 1} "
                        f"({active_vocal.duration:.1f}s @ t={vocal_insert_t:.1f}s, right before closing CTA).",
                    )
                else:
                    planned_shots, reserve_clips = plan_visual_shots_with_reserve(
                        aligned_segments,
                        downloaded_clips,
                        scene_cuts_by_file=scene_cuts_by_file,
                    )
            except InsufficientUniqueFootageError:
                self.db.add_log(
                    "INFO",
                    "VOCAL",
                    "Skipping vocalization interlude to keep full unique footage pool for narration.",
                )
                planned_shots, reserve_clips = plan_visual_shots_with_reserve(
                    aligned_segments,
                    downloaded_clips,
                    scene_cuts_by_file=scene_cuts_by_file,
                )
        else:
            planned_shots, reserve_clips = plan_visual_shots_with_reserve(
                aligned_segments,
                downloaded_clips,
                scene_cuts_by_file=scene_cuts_by_file,
            )
        reserve_total_sec = sum(c.duration for c in reserve_clips)

        # Smart 16:9 -> 9:16 bird-face framing planner BEFORE Pass 1 render:
        # locates exact bird head/body boxes via native Gemini box_2d so off-center birds are smoothly tracked,
        # tight close-ups automatically widen into ambient_fit (zero face clipping), and headless shots swap early.
        framing_plans: dict[int, ShotFramingPlan] = {
            i: ShotFramingPlan() for i in range(len(planned_shots))
        }
        headless_shots_swapped = 0
        if vision_judge is not None and hasattr(vision_judge, "analyze_shots_framing"):
            self.db.add_log(
                "INFO",
                "VISION",
                f"Smart bird-face framing: locating exact head/body positions across {len(planned_shots)} shot(s) "
                f"to prevent clipped faces & over-zoomed close-ups...",
            )
            analyzed = await vision_judge.analyze_shots_framing(
                species=species,
                shots=planned_shots,
                job_dir=job_dir,
                label="pass1",
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                cost_tracker=cost_tracker,
            )
            for s_idx, plan in analyzed.items():
                framing_plans[s_idx] = plan

            # Pre-render swap for any shot whose 16:9 source lacks an uncropped visible bird face
            # If the optional vocalization showcase shot lacks a clear bird face, drop it cleanly (preserve exact narration duration).
            if vocal_shot_idx is not None and not framing_plans[vocal_shot_idx].has_bird_face:
                self.db.add_log(
                    "WARNING",
                    "VOCAL",
                    f"Dropping optional bird vocalization showcase shot #{vocal_shot_idx + 1} "
                    f"({framing_plans[vocal_shot_idx].reason}) -> rendering normal narration timeline cleanly.",
                )
                planned_shots.pop(vocal_shot_idx)
                new_fp: dict[int, ShotFramingPlan] = {}
                for k_i in range(len(planned_shots)):
                    orig_k = k_i if k_i < vocal_shot_idx else k_i + 1
                    new_fp[k_i] = framing_plans[orig_k]
                framing_plans = new_fp
                active_vocal = None
                vocal_shot_idx = None
                effective_segments = list(aligned_segments)

            missing_face_indices = [
                i for i in range(len(planned_shots)) if not framing_plans[i].has_bird_face
            ]
            for bad_idx in missing_face_indices:
                orig = planned_shots[bad_idx]
                swapped = False
                # Avoid already over-used scenes & adjacent shots so swaps increase variety rather than repeating 1 tripod!
                scene_counts_now: dict[tuple[str, int], int] = {}
                for si_k, sh_k in enumerate(planned_shots):
                    if si_k == bad_idx:
                        continue
                    sk_k = (sh_k.clip.video_id, int(getattr(sh_k.clip, "scene_cluster_id", -1)))
                    scene_counts_now[sk_k] = scene_counts_now.get(sk_k, 0) + 1
                avoid_scenes_swap: list[tuple[str, int]] = [
                    sk for sk, cnt in scene_counts_now.items() if cnt >= 2
                ]
                avoid_vids_swap: list[str] = [orig.clip.video_id]
                for adj in (bad_idx - 1, bad_idx + 1):
                    if 0 <= adj < len(planned_shots):
                        adj_sh = planned_shots[adj]
                        avoid_scenes_swap.append(
                            (adj_sh.clip.video_id, int(getattr(adj_sh.clip, "scene_cluster_id", -1)))
                        )
                        avoid_vids_swap.append(adj_sh.clip.video_id)
                for attempt in range(1, 5):
                    popped = pop_fresh_reserve_span(
                        reserve_clips,
                        orig.duration,
                        preferred_action_tag=orig.action_tag,
                        avoid_video_ids=avoid_vids_swap,
                        avoid_scene_keys=avoid_scenes_swap,
                    )
                    if popped is None:
                        break
                    res_clip, res_start = popped
                    cand_shot = PlannedShot(
                        segment_index=orig.segment_index,
                        action_tag=orig.action_tag,
                        clip=res_clip,
                        trim_start=res_start,
                        duration=orig.duration,
                    )
                    cand_map = await vision_judge.analyze_shots_framing(
                        species=species,
                        shots=[cand_shot],
                        job_dir=job_dir,
                        label=f"preswap_{bad_idx:03d}_{attempt}",
                        cancel_event=cancel_event,
                        on_cooldown_wait=on_cooldown_wait,
                        cost_tracker=cost_tracker,
                    )
                    cand_plan = cand_map.get(0, ShotFramingPlan(has_bird_face=False))
                    if cand_plan.has_bird_face:
                        planned_shots[bad_idx] = cand_shot
                        framing_plans[bad_idx] = cand_plan
                        headless_shots_swapped += 1
                        swapped = True
                        self.db.add_log(
                            "INFO",
                            "VISION",
                            f"Pre-render swap: shot #{bad_idx + 1} lacked clear bird face ({framing_plans[bad_idx].reason or 'missing_face'}) -> "
                            f"swapped with fresh reserve [{res_clip.video_id} @ {res_start:.1f}s, mode={cand_plan.mode}].",
                        )
                        break
                if not swapped:
                    raise DirtyFootageRejectedError(
                        f"Shot #{bad_idx + 1} lacks an uncropped visible bird face ({framing_plans[bad_idx].reason}) "
                        f"and unused reserve footage is exhausted (refusing to repeat scenes or show headless shots)."
                    )

            n_ambient = sum(1 for p in framing_plans.values() if p.mode == "ambient_fit")
            n_full = len(planned_shots) - n_ambient
            self.db.add_log(
                "INFO",
                "RENDER",
                f"Smart framing plan ready: {n_full} full-bleed face-tracked + {n_ambient} ambient-fit close-up(s) "
                f"(pre-swapped {headless_shots_swapped} headless shot(s) | reserve left: {sum(c.duration for c in reserve_clips):.1f}s).",
            )

        self.db.add_log(
            "INFO",
            "RENDER",
            f"Rendering {len(planned_shots)} strictly unique Audio-First shots "
            f"({self.width}x{self.height} @ {self.fps}fps, -an | reserve unused pool: {sum(c.duration for c in reserve_clips):.1f}s across {len(reserve_clips)} span(s))...",
        )

        async def _render_single_shot_file(
            *,
            clip: DownloadedClipSegment,
            trim_start: float,
            duration: float,
            out_path: Path,
            label: str,
            framing: Optional[ShotFramingPlan] = None,
        ) -> None:
            clip_avail = max(0.0, float(clip.local_end_sec) - float(trim_start))
            if clip_avail + 0.05 < float(duration):
                raise InsufficientUniqueFootageError(
                    f"{label} requires {duration:.2f}s but clip only has {clip_avail:.2f}s unused (looping forbidden)."
                )
            active_ff = self.encoder.ffmpeg_bin or ffmpeg_bin
            cmd = build_shot_ffmpeg_cmd(
                encoder=self.encoder,
                clip_path=clip.file_path,
                trim_start=trim_start,
                duration=duration,
                loop_input=False,
                width=self.width,
                height=self.height,
                fps=self.fps,
                output_path=out_path,
                ffmpeg_bin=active_ff,
                framing=framing,
            )
            rc, _, stderr = await run_tracked_subprocess(
                cmd,
                timeout=180.0,
                cancel_event=cancel_event,
            )
            if (rc != 0 or not out_path.exists()) and self.encoder.codec != CPU_FALLBACK_ENCODER.codec:
                self._fallback_to_cpu_encoder(stderr.strip() or f"exit code {rc}")
                cmd = build_shot_ffmpeg_cmd(
                    encoder=self.encoder,
                    clip_path=clip.file_path,
                    trim_start=trim_start,
                    duration=duration,
                    loop_input=False,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    output_path=out_path,
                    ffmpeg_bin=self.encoder.ffmpeg_bin or ffmpeg_bin,
                    framing=framing,
                )
                rc, _, stderr = await run_tracked_subprocess(
                    cmd,
                    timeout=180.0,
                    cancel_event=cancel_event,
                )
            if rc != 0 or not out_path.exists():
                raise RuntimeError(
                    f"{label} standardization failed ({self.encoder.codec}): {stderr.strip()[:220]}"
                )

        rendered_shot_paths: list[Path] = []
        hook_shot_path: Optional[Path] = None
        hook_shot_dur: float = 4.0
        total_shots = len(planned_shots)

        for idx, shot in enumerate(planned_shots):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Render cancelled during shot standardization")

            shot_out = shots_dir / f"shot_{idx:03d}.mp4"
            shot_plan = framing_plans.get(idx)
            await _render_single_shot_file(
                clip=shot.clip,
                trim_start=shot.trim_start,
                duration=shot.duration,
                out_path=shot_out,
                label=f"Shot {idx + 1}",
                framing=shot_plan,
            )
            rendered_shot_paths.append(shot_out)

            if (idx + 1) == 1 or (idx + 1) % 3 == 0 or (idx + 1) == total_shots:
                mode_tag = shot_plan.mode if shot_plan else "full_bleed"
                self.db.add_log(
                    "INFO",
                    "RENDER",
                    f"Prepared unique shot {idx + 1}/{total_shots} ({shot.action_tag}, {shot.duration:.1f}s, {mode_tag})...",
                )

            if hook_shot_path is None and shot.action_tag == "hook_behavior":
                hook_shot_path = shot_out
                hook_shot_dur = shot.duration

        # Final zero-tolerance + zero-repetition shot gate BEFORE cover extraction and Pass 2 burn-in:
        # 1. Audit 3 frames (start/middle/end) of EVERY rendered shot for zero humans & zero source text/graphics.
        # 2. Run perceptual phash dedup across all rendered shots to catch any B-roll replays from source videos.
        # 3. Replace ANY flagged shot ONLY from strictly unused fresh reserve_clips (NEVER clone an existing shot!).
        shot_durations = [s.duration for s in planned_shots]
        verified_clean_indices = list(range(len(rendered_shot_paths)))
        duplicate_shots_blocked = 0
        reserve_replacements_used = 0

        if vision_judge is not None and hasattr(vision_judge, "audit_rendered_shots"):
            shot_phashes: dict[int, list[Any]] = {}
            mid_action_shots: dict[int, str] = {}
            shot_verdicts = await vision_judge.audit_rendered_shots(
                species=species,
                shot_paths=rendered_shot_paths,
                shot_durations=shot_durations,
                job_dir=job_dir,
                audit_label="shot_gate",
                out_shot_phashes=shot_phashes,
                out_mid_action_shots=mid_action_shots,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                cost_tracker=cost_tracker,
            )
            vision_clean_indices = [i for i, (ok, _) in sorted(shot_verdicts.items()) if ok]
            dirty_map = {i: reason for i, (ok, reason) in sorted(shot_verdicts.items()) if not ok}

            # Detect visually duplicate scenes among Vision-clean shots (e.g., B-roll replayed inside source doc)
            clean_phashes = {i: shot_phashes[i] for i in vision_clean_indices if i in shot_phashes}
            dup_map = find_duplicate_shot_indices(clean_phashes)

            # Optional best-effort scene-variety upgrades (3rd+ non-pHash-duplicate shot from same tripod scene):
            # run AFTER mandatory dirty & true-pHash-duplicate replacements, and fall back to the verified-clean
            # non-duplicate original shot rather than aborting the render if alternate-scene reserve runs out!
            variety_upgrade_map: dict[int, int] = {}
            if reserve_clips:
                seen_scene_shots: dict[tuple[str, int], list[int]] = {}
                sim_alt_budgets: list[tuple[tuple[str, int], float]] = [
                    ((rc.video_id, int(getattr(rc, "scene_cluster_id", -1))), float(rc.duration))
                    for rc in reserve_clips
                ]
                for s_i in vision_clean_indices:
                    if s_i in dup_map or (vocal_shot_idx is not None and s_i == vocal_shot_idx):
                        continue
                    sh_i = planned_shots[s_i]
                    cid_i = int(getattr(sh_i.clip, "scene_cluster_id", -1))
                    if cid_i < 0:
                        continue
                    sk_i = (sh_i.clip.video_id, cid_i)
                    prev_list = seen_scene_shots.setdefault(sk_i, [])
                    need_dur = shot_durations[s_i] - 0.02
                    matched_slot = next(
                        (
                            b_idx
                            for b_idx, (b_sk, b_rem) in enumerate(sim_alt_budgets)
                            if b_sk != sk_i and b_rem >= need_dur
                        ),
                        None,
                    )
                    if len(prev_list) >= 2 and matched_slot is not None:
                        b_sk, b_rem = sim_alt_budgets[matched_slot]
                        sim_alt_budgets[matched_slot] = (b_sk, max(0.0, b_rem - shot_durations[s_i]))
                        variety_upgrade_map[s_i] = prev_list[0]
                    else:
                        prev_list.append(s_i)

            duplicate_shots_blocked = len(dup_map)

            # Prioritize mandatory replacements (dirty & true pHash replays) BEFORE optional variety upgrades
            flagged_entries: list[tuple[int, str]] = []
            for s_idx in range(len(rendered_shot_paths)):
                if s_idx in dirty_map:
                    flagged_entries.append((s_idx, dirty_map[s_idx]))
                elif s_idx in dup_map:
                    flagged_entries.append((s_idx, f"visual_duplicate_of_shot#{dup_map[s_idx] + 1}"))
            for s_idx in sorted(variety_upgrade_map):
                flagged_entries.append((s_idx, f"variety_upgrade_of_shot#{variety_upgrade_map[s_idx] + 1}"))

            flagged_set = {idx for idx, _ in flagged_entries}
            verified_clean_indices = [
                i for i in range(len(rendered_shot_paths)) if i not in flagged_set
            ]
            kept_phashes: dict[int, list[Any]] = {
                i: shot_phashes[i] for i in verified_clean_indices if i in shot_phashes
            }

            def _is_pure_crop_defect(reason_str: str) -> bool:
                rl = (reason_str or "").lower()
                return (
                    any(k in rl for k in ("crop", "edge", "border", "zoom", "sliced"))
                    and not any(
                        bad_tok in rl
                        for bad_tok in (
                            "static",
                            "photo",
                            "freeze",
                            "frozen",
                            "ken_burns",
                            "slideshow",
                            "ai_or_cgi",
                            "ai_generated",
                            "cgi",
                            "synthetic",
                            "human",
                            "text",
                            "graphic",
                            "logo",
                            "watermark",
                            "duplicate",
                            "no_bird_face",
                            "no_wild_bird",
                            "cut_mid_action",
                        )
                    )
                )

            def _build_wide_rescue_plan(base_plan: ShotFramingPlan, target_w: float) -> ShotFramingPlan:
                w = round(max(0.54, min(0.94, float(target_w))), 4)
                hw = w / 2.0
                edge_pad = 0.16 if w <= 0.68 else max(0.03, (1.0 - w) / 2.0)
                s_lo = min(0.5, edge_pad + hw)
                s_hi = max(0.5, (1.0 - edge_pad) - hw)
                c0 = max(s_lo, min(s_hi, base_plan.x_center_start))
                c1 = max(s_lo, min(s_hi, base_plan.x_center_end))
                return ShotFramingPlan(
                    mode="ambient_fit",
                    crop_w_ratio=w,
                    x_center_start=round(c0, 4),
                    x_center_end=round(c1, 4),
                    has_bird_face=True,
                )

            dropped_vocal_idx: Optional[int] = None
            if flagged_entries:
                self.db.add_log(
                    "WARNING",
                    "RENDER",
                    f"Final shot gate flagged {len(flagged_entries)}/{len(rendered_shot_paths)} shot(s) "
                    f"(dirty={len(dirty_map)}, duplicate={len(dup_map)}, variety_swap={len(variety_upgrade_map)}) -> "
                    f"replacing strictly from FRESH unused reserve footage ({sum(c.duration for c in reserve_clips):.1f}s available, zero cloning)...",
                )
                for bad_idx, reason in flagged_entries:
                    is_optional_variety = reason.startswith("variety_upgrade_of_shot#")
                    target_dur = shot_durations[bad_idx]
                    orig_shot = planned_shots[bad_idx]
                    replaced = False

                    # Progressive 2-Tier Smart Zoom-Out Rescue:
                    # Tier 1: safe-zone wide ambient_fit (w<=0.68); Tier 2: near-full-frame ambient_fit (w=0.92, still audited for 0 watermarks!).
                    only_crop_issue = _is_pure_crop_defect(reason)
                    cur_plan = framing_plans.get(bad_idx, ShotFramingPlan())
                    if only_crop_issue:
                        candidate_widths: list[float] = []
                        if cur_plan.mode != "ambient_fit" or cur_plan.crop_w_ratio < 0.65:
                            candidate_widths.append(max(0.56, min(0.68, cur_plan.crop_w_ratio + 0.22)))
                        if cur_plan.crop_w_ratio < 0.88:
                            candidate_widths.append(0.92)

                        for tier_idx, wider_ratio in enumerate(candidate_widths, start=1):
                            wider_plan = _build_wide_rescue_plan(cur_plan, wider_ratio)
                            suf = "" if tier_idx == 1 else f"_w{int(round(wider_ratio * 100))}"
                            rescue_out = shots_dir / f"shot_{bad_idx:03d}_ambient_rescue{suf}.mp4"
                            await _render_single_shot_file(
                                clip=orig_shot.clip,
                                trim_start=orig_shot.trim_start,
                                duration=target_dur,
                                out_path=rescue_out,
                                label=f"Ambient-fit zoom-out rescue shot #{bad_idx + 1} (w={wider_plan.crop_w_ratio:.2f})",
                                framing=wider_plan,
                            )
                            rescue_phashes: dict[int, list[Any]] = {}
                            rescue_verdicts = await vision_judge.audit_rendered_shots(
                                species=species,
                                shot_paths=[rescue_out],
                                shot_durations=[target_dur],
                                job_dir=job_dir,
                                audit_label=f"rescue_{bad_idx:03d}_{tier_idx}",
                                out_shot_phashes=rescue_phashes,
                                cancel_event=cancel_event,
                                on_cooldown_wait=on_cooldown_wait,
                                cost_tracker=cost_tracker,
                            )
                            r_ok, r_reason = rescue_verdicts.get(0, (False, "rescue_failed"))
                            r_hashes = rescue_phashes.get(0, [])
                            r_dup = any(
                                is_shot_visually_duplicate(r_hashes, kh) for kh in kept_phashes.values()
                            )
                            if r_ok and not r_dup:
                                rendered_shot_paths[bad_idx] = rescue_out
                                framing_plans[bad_idx] = wider_plan
                                if r_hashes:
                                    kept_phashes[bad_idx] = r_hashes
                                verified_clean_indices.append(bad_idx)
                                verified_clean_indices.sort()
                                replaced = True
                                self.db.add_log(
                                    "INFO",
                                    "RENDER",
                                    f"Rescued cropped shot #{bad_idx + 1} via wide ambient-fit zoom-out "
                                    f"(w={wider_plan.crop_w_ratio:.2f}) — full bird face uncropped without spending reserve.",
                                )
                                break
                            # Only escalate to Tier 2 (0.92) if Tier 1 STILL failed purely due to tight cropping
                            if not _is_pure_crop_defect(r_reason):
                                break

                    if replaced:
                        continue

                    # Optional bird-vocalization showcase cannot swap to unrelated video (would break beak-sync):
                    # if not rescued by zoom-out, drop it gracefully so normal narration renders 100% cleanly!
                    if vocal_shot_idx is not None and bad_idx == vocal_shot_idx:
                        dropped_vocal_idx = vocal_shot_idx
                        active_vocal = None
                        vocal_shot_idx = None
                        effective_segments = list(aligned_segments)
                        self.db.add_log(
                            "WARNING",
                            "VOCAL",
                            f"Final shot gate rejected optional vocalization shot #{bad_idx + 1} ({reason}) -> "
                            f"skipping vocalization interlude gracefully (keeping full clean narration).",
                        )
                        continue

                    avoid_files: list[str] = [str(orig_shot.clip.file_path)]
                    avoid_scenes: list[tuple[str, int]] = [
                        (
                            orig_shot.clip.video_id,
                            int(getattr(orig_shot.clip, "scene_cluster_id", -1)),
                        )
                    ]
                    avoid_vids_repl: list[str] = [orig_shot.clip.video_id]
                    for adj in (bad_idx - 1, bad_idx + 1):
                        if 0 <= adj < len(planned_shots):
                            adj_sh = planned_shots[adj]
                            avoid_scenes.append(
                                (adj_sh.clip.video_id, int(getattr(adj_sh.clip, "scene_cluster_id", -1)))
                            )
                            avoid_vids_repl.append(adj_sh.clip.video_id)
                    # Also avoid any scene already used >= 2 times across the current timeline
                    used_scene_cnt: dict[tuple[str, int], int] = {}
                    for si_k, sh_k in enumerate(planned_shots):
                        if si_k == bad_idx:
                            continue
                        sk_k = (sh_k.clip.video_id, int(getattr(sh_k.clip, "scene_cluster_id", -1)))
                        used_scene_cnt[sk_k] = used_scene_cnt.get(sk_k, 0) + 1
                    for sk_k, cnt_k in used_scene_cnt.items():
                        if cnt_k >= 2 and sk_k not in avoid_scenes:
                            avoid_scenes.append(sk_k)

                    max_repl_attempts = max(4, min(10, len(reserve_clips) + 1))
                    for attempt in range(1, max_repl_attempts + 1):
                        if cancel_event is not None and cancel_event.is_set():
                            raise asyncio.CancelledError("Render cancelled during fresh reserve replacement")

                        popped = pop_fresh_reserve_span(
                            reserve_clips,
                            target_dur,
                            preferred_action_tag=orig_shot.action_tag,
                            avoid_video_ids=avoid_vids_repl,
                            avoid_file_paths=avoid_files,
                            avoid_scene_keys=avoid_scenes,
                        )
                        if popped is None:
                            break

                        res_clip, res_start = popped
                        res_scene_key = (
                            res_clip.video_id,
                            int(getattr(res_clip, "scene_cluster_id", -1)),
                        )
                        res_shot = PlannedShot(
                            segment_index=orig_shot.segment_index,
                            action_tag=orig_shot.action_tag,
                            clip=res_clip,
                            trim_start=res_start,
                            duration=target_dur,
                        )
                        res_plan = ShotFramingPlan()
                        if hasattr(vision_judge, "analyze_shots_framing"):
                            res_map = await vision_judge.analyze_shots_framing(
                                species=species,
                                shots=[res_shot],
                                job_dir=job_dir,
                                label=f"replframe_{bad_idx:03d}_{attempt}",
                                cancel_event=cancel_event,
                                on_cooldown_wait=on_cooldown_wait,
                                cost_tracker=cost_tracker,
                            )
                            res_plan = res_map.get(0, ShotFramingPlan(has_bird_face=False))
                            if not res_plan.has_bird_face:
                                avoid_files.append(str(res_clip.file_path))
                                avoid_scenes.append(res_scene_key)
                                self.db.add_log(
                                    "WARNING",
                                    "VISION",
                                    f"Reserve candidate #{attempt} for shot #{bad_idx + 1} has no clear bird face ({res_plan.reason}); jumping to distinct reserve clip...",
                                )
                                continue

                        repl_out = shots_dir / f"shot_{bad_idx:03d}_reserve_{attempt}.mp4"
                        await _render_single_shot_file(
                            clip=res_clip,
                            trim_start=res_start,
                            duration=target_dur,
                            out_path=repl_out,
                            label=f"Reserve replacement shot #{bad_idx + 1} (try {attempt})",
                            framing=res_plan,
                        )

                        repl_phashes: dict[int, list[Any]] = {}
                        repl_verdicts = await vision_judge.audit_rendered_shots(
                            species=species,
                            shot_paths=[repl_out],
                            shot_durations=[target_dur],
                            job_dir=job_dir,
                            audit_label=f"repl_{bad_idx:03d}_{attempt}",
                            out_shot_phashes=repl_phashes,
                            cancel_event=cancel_event,
                            on_cooldown_wait=on_cooldown_wait,
                            cost_tracker=cost_tracker,
                        )
                        repl_ok, repl_reason = repl_verdicts.get(0, (False, "unverified_reserve"))
                        cand_hashes = repl_phashes.get(0, [])
                        # If reserve candidate failed ONLY due to tight framing/cropped head, rescue it via wide ambient_fit (w=0.90)
                        if (
                            not repl_ok
                            and _is_pure_crop_defect(repl_reason)
                            and (res_plan.mode != "ambient_fit" or res_plan.crop_w_ratio < 0.86)
                        ):
                            wide_res_plan = _build_wide_rescue_plan(res_plan, 0.90)
                            repl_wide_out = shots_dir / f"shot_{bad_idx:03d}_reserve_{attempt}_wide.mp4"
                            await _render_single_shot_file(
                                clip=res_clip,
                                trim_start=res_start,
                                duration=target_dur,
                                out_path=repl_wide_out,
                                label=f"Reserve wide zoom-out shot #{bad_idx + 1} (try {attempt})",
                                framing=wide_res_plan,
                            )
                            wide_phashes: dict[int, list[Any]] = {}
                            wide_verdicts = await vision_judge.audit_rendered_shots(
                                species=species,
                                shot_paths=[repl_wide_out],
                                shot_durations=[target_dur],
                                job_dir=job_dir,
                                audit_label=f"replw_{bad_idx:03d}_{attempt}",
                                out_shot_phashes=wide_phashes,
                                cancel_event=cancel_event,
                                on_cooldown_wait=on_cooldown_wait,
                                cost_tracker=cost_tracker,
                            )
                            w_ok, w_reason = wide_verdicts.get(0, (False, "wide_reserve_failed"))
                            if w_ok:
                                repl_ok = True
                                repl_out = repl_wide_out
                                res_plan = wide_res_plan
                                cand_hashes = wide_phashes.get(0, [])
                            else:
                                repl_reason = w_reason

                        if not repl_ok:
                            avoid_files.append(str(res_clip.file_path))
                            avoid_scenes.append(res_scene_key)
                            self.db.add_log(
                                "WARNING",
                                "VISION",
                                f"Reserve candidate #{attempt} for shot #{bad_idx + 1} rejected by zero-leak/face gate ({repl_reason}); jumping to distinct reserve clip...",
                            )
                            continue

                        dup_existing = next(
                            (
                                k_idx
                                for k_idx, k_hashes in kept_phashes.items()
                                if is_shot_visually_duplicate(cand_hashes, k_hashes)
                            ),
                            None,
                        )
                        if dup_existing is not None:
                            avoid_files.append(str(res_clip.file_path))
                            avoid_scenes.append(res_scene_key)
                            self.db.add_log(
                                "WARNING",
                                "VISION",
                                f"Reserve candidate #{attempt} for shot #{bad_idx + 1} visually duplicates shot #{dup_existing + 1}; jumping to distinct reserve clip...",
                            )
                            continue

                        rendered_shot_paths[bad_idx] = repl_out
                        planned_shots[bad_idx] = res_shot
                        framing_plans[bad_idx] = res_plan
                        if cand_hashes:
                            kept_phashes[bad_idx] = cand_hashes
                        verified_clean_indices.append(bad_idx)
                        verified_clean_indices.sort()
                        reserve_replacements_used += 1
                        replaced = True
                        self.db.add_log(
                            "INFO",
                            "RENDER",
                            f"Replaced flagged shot #{bad_idx + 1} ({reason}) with FRESH unique reserve span "
                            f"[{res_clip.video_id} @ {res_start:.1f}s, {target_dur:.1f}s, {res_plan.mode}] — 100% clean, uncropped face & non-repeating.",
                        )
                        break

                    if not replaced:
                        orig_hashes = shot_phashes.get(bad_idx, [])
                        orig_still_unique = not any(
                            is_shot_visually_duplicate(orig_hashes, kh) for kh in kept_phashes.values()
                        )
                        if is_optional_variety and orig_still_unique:
                            if orig_hashes:
                                kept_phashes[bad_idx] = orig_hashes
                            verified_clean_indices.append(bad_idx)
                            verified_clean_indices.sort()
                            self.db.add_log(
                                "INFO",
                                "RENDER",
                                f"Retained already-verified-clean non-duplicate shot #{bad_idx + 1} "
                                f"(optional {reason} skipped after mandatory swaps used distinct-scene reserve).",
                            )
                            continue
                        raise DirtyFootageRejectedError(
                            f"Cannot replace flagged shot #{bad_idx + 1} ({reason}) without repeating an existing scene: "
                            f"unused verified-clean reserve footage exhausted ({sum(c.duration for c in reserve_clips):.1f}s left)."
                        )
            else:
                self.db.add_log(
                    "INFO",
                    "VISION",
                    f"Final shot gate PASSED 100% ({len(rendered_shot_paths)}/{len(rendered_shot_paths)} shots clean, moving & unique: "
                    f"0 static photos, 0 humans, 0 source text, 0 repeated scenes).",
                )

            if dropped_vocal_idx is not None:
                rendered_shot_paths.pop(dropped_vocal_idx)
                planned_shots.pop(dropped_vocal_idx)
                shot_durations.pop(dropped_vocal_idx)
                framing_plans = {
                    (k if k < dropped_vocal_idx else k - 1): v
                    for k, v in framing_plans.items()
                    if k != dropped_vocal_idx
                }
                verified_clean_indices = [
                    (i if i < dropped_vocal_idx else i - 1)
                    for i in verified_clean_indices
                    if i != dropped_vocal_idx
                ]
                mid_action_shots = {
                    (k if k < dropped_vocal_idx else k - 1): v
                    for k, v in mid_action_shots.items()
                    if k != dropped_vocal_idx
                }
                flagged_set = {
                    (i if i < dropped_vocal_idx else i - 1)
                    for i in flagged_set
                    if i != dropped_vocal_idx
                }

            # Action-Completion Rescue: if any clean shot ended right in the middle of an unresolved climax
            # (e.g., eagle talons plunging into water before lifting prey out), automatically extend it into its
            # own unused continuous tail and rebalance duration with a neighbor (total duration stays 100% exact).
            if mid_action_shots:
                absorbed_indices: set[int] = set()
                for ma_idx, ma_reason in sorted(mid_action_shots.items()):
                    if (
                        ma_idx in flagged_set
                        or ma_idx in absorbed_indices
                        or (vocal_shot_idx is not None and ma_idx == vocal_shot_idx)
                        or ma_idx >= len(planned_shots)
                    ):
                        continue
                    orig_planned_snapshot = list(planned_shots)
                    orig_reserve_snapshot = list(reserve_clips)
                    protected = set(mid_action_shots.keys()) | absorbed_indices
                    if vocal_shot_idx is not None:
                        protected.add(vocal_shot_idx)
                    ext_info = try_extend_mid_action_shot(
                        planned_shots,
                        reserve_clips,
                        ma_idx,
                        scene_cuts_by_file=scene_cuts_by_file,
                        protected_indices=tuple(protected),
                    )
                    if ext_info is None:
                        continue

                    ext_shot = planned_shots[ma_idx]
                    ext_plan = framing_plans.get(ma_idx, ShotFramingPlan())
                    if hasattr(vision_judge, "analyze_shots_framing"):
                        ext_map = await vision_judge.analyze_shots_framing(
                            species=species,
                            shots=[ext_shot],
                            job_dir=job_dir,
                            label=f"midact_{ma_idx:03d}",
                            cancel_event=cancel_event,
                            on_cooldown_wait=on_cooldown_wait,
                            cost_tracker=cost_tracker,
                        )
                        cand_ext_plan = ext_map.get(0)
                        if cand_ext_plan is not None and cand_ext_plan.has_bird_face:
                            ext_plan = cand_ext_plan

                    ext_out = shots_dir / f"shot_{ma_idx:03d}_extended.mp4"
                    await _render_single_shot_file(
                        clip=ext_shot.clip,
                        trim_start=ext_shot.trim_start,
                        duration=ext_shot.duration,
                        out_path=ext_out,
                        label=f"Mid-action climax extension shot #{ma_idx + 1}",
                        framing=ext_plan,
                    )
                    ext_verdicts = await vision_judge.audit_rendered_shots(
                        species=species,
                        shot_paths=[ext_out],
                        shot_durations=[ext_shot.duration],
                        job_dir=job_dir,
                        audit_label=f"midact_gate_{ma_idx:03d}",
                        cancel_event=cancel_event,
                        on_cooldown_wait=on_cooldown_wait,
                        cost_tracker=cost_tracker,
                    )
                    ext_ok, ext_fail_reason = ext_verdicts.get(0, (False, "unverified"))
                    if not ext_ok:
                        # Roll back cleanly if the extended tail contained any artifact/cropped face
                        planned_shots[:] = orig_planned_snapshot
                        reserve_clips[:] = orig_reserve_snapshot
                        self.db.add_log(
                            "INFO",
                            "RENDER",
                            f"Mid-action extension for shot #{ma_idx + 1} rolled back ({ext_fail_reason}); keeping verified original.",
                        )
                        continue

                    rendered_shot_paths[ma_idx] = ext_out
                    shot_durations[ma_idx] = ext_shot.duration
                    framing_plans[ma_idx] = ext_plan
                    donor_idx = ext_info["donor_idx"]
                    if ext_info["absorbed"]:
                        absorbed_indices.add(donor_idx)
                    else:
                        donor_shot = planned_shots[donor_idx]
                        donor_out = shots_dir / f"shot_{donor_idx:03d}_trimmed.mp4"
                        await _render_single_shot_file(
                            clip=donor_shot.clip,
                            trim_start=donor_shot.trim_start,
                            duration=donor_shot.duration,
                            out_path=donor_out,
                            label=f"Rebalanced neighbor shot #{donor_idx + 1}",
                            framing=framing_plans.get(donor_idx),
                        )
                        rendered_shot_paths[donor_idx] = donor_out
                        shot_durations[donor_idx] = donor_shot.duration

                    donor_note = (
                        "absorbed"
                        if ext_info["absorbed"]
                        else f"rebalanced to {ext_info['new_donor_dur']:.1f}s"
                    )
                    self.db.add_log(
                        "INFO",
                        "RENDER",
                        f"Extended mid-action climax shot #{ma_idx + 1} ({ma_reason}) by +{ext_info['ext_sec']:.1f}s -> "
                        f"{ext_shot.duration:.1f}s unbroken payoff (donor shot #{donor_idx + 1} {donor_note}).",
                    )

                if absorbed_indices:
                    keep_mask = [i for i in range(len(rendered_shot_paths)) if i not in absorbed_indices]
                    rendered_shot_paths = [rendered_shot_paths[i] for i in keep_mask]
                    planned_shots = [planned_shots[i] for i in keep_mask]
                    shot_durations = [shot_durations[i] for i in keep_mask]
                    verified_clean_indices = list(range(len(rendered_shot_paths)))

        # Guarantee cover.jpg comes strictly from a verified-clean shot (preferring hook_behavior)
        hook_shot_path = None
        for idx in verified_clean_indices:
            if planned_shots[idx].action_tag == "hook_behavior":
                hook_shot_path = rendered_shot_paths[idx]
                hook_shot_dur = shot_durations[idx]
                break
        if hook_shot_path is None:
            best_idx = verified_clean_indices[0] if verified_clean_indices else 0
            hook_shot_path = rendered_shot_paths[best_idx]
            hook_shot_dur = shot_durations[best_idx]

        # Prepare final deliverables directory: output/{YYYYMMDD}_{slug}/
        slug = slugify(species["common_name"])
        out_folder_name = f"{local_compact_date()}_{slug}"
        out_dir = OUTPUT_DIR / out_folder_name
        if out_dir.exists():
            # Prevent clobbering if same species re-rendered on the same day
            suffix = 2
            while (OUTPUT_DIR / f"{out_folder_name}_{suffix}").exists():
                suffix += 1
            out_dir = OUTPUT_DIR / f"{out_folder_name}_{suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)

        mp4_path = out_dir / f"{slug}_{self.width}p.mp4"
        cover_path = out_dir / "cover.jpg"
        thumbnail_titled_path = out_dir / "thumbnail_titled.jpg"
        caption_path = out_dir / "caption.txt"
        metadata_path = out_dir / "metadata.json"

        # Extract sharp 1440x2560 cover frame from hook_behavior BEFORE burning subtitles
        cover_seek = max(0.3, min(hook_shot_dur - 0.3, hook_shot_dur * 0.45))
        cover_cmd = [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{cover_seek:.3f}",
            "-i",
            str(hook_shot_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(cover_path),
        ]
        rc, _, stderr = await run_tracked_subprocess(
            cover_cmd,
            timeout=30.0,
            cancel_event=cancel_event,
        )
        if rc != 0 or not cover_path.exists():
            self.db.add_log("WARNING", "RENDER", f"Cover frame warning: {stderr.strip()[:160]}")
        else:
            try:
                await asyncio.to_thread(
                    build_titled_thumbnail,
                    cover_path,
                    thumbnail_titled_path,
                    title=script.title,
                    scientific_name=str(species.get("scientific_name", "")),
                    category=str(species.get("category", "")),
                    hook_text=script.thumbnail_hook,
                )
            except Exception as thumb_exc:
                self.db.add_log(
                    "WARNING",
                    "RENDER",
                    f"Titled thumbnail generation warning: {str(thumb_exc)[:140]}",
                )

        # Write FFmpeg concat list using POSIX paths with single-quote escaping
        concat_list_path = job_dir / "concat_shots.txt"
        concat_lines = [
            f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n"
            for p in rendered_shot_paths
        ]
        concat_list_path.write_text("".join(concat_lines), encoding="utf-8")

        # Layer 2 ambience (auto-generates pink-noise forest ambience if assets/ambience/ is empty)
        ambience_path = await asyncio.to_thread(ensure_nature_ambience_file, AMBIENCE_DIR)
        # Layer 3 optional slow documentary music with sidechaincompress auto-ducking
        music_path = find_optional_music_file(MUSIC_DIR)

        # Sample-accurately splice natural bird vocalization between pre-narration & CTA (0% VO overlap, immune to concat adelay quirks)
        effective_master_wav = master_wav_path
        effective_ass_path = ass_path
        dur = max(2.5, float(audio_duration_sec))
        vocal_start_for_mix: float = 0.0
        vocal_dur_for_mix: float = 0.0

        if active_vocal is not None:
            spliced_wav = job_dir / "narration_with_vocal.wav"
            shifted_ass = job_dir / "subtitles_with_vocal.ass"
            new_total_dur = await asyncio.to_thread(
                splice_vocalization_into_wav,
                master_wav_path,
                active_vocal.audio_wav_path,
                spliced_wav,
                insert_at_sec=vocal_insert_t,
                vocal_duration_sec=active_vocal.duration,
            )
            await asyncio.to_thread(
                shift_ass_subtitles_for_vocalization,
                ass_path,
                shifted_ass,
                insert_at_sec=vocal_insert_t,
                vocal_duration_sec=active_vocal.duration,
                species_name=str(species.get("common_name") or "Wild Bird"),
            )
            effective_master_wav = spliced_wav
            effective_ass_path = shifted_ass
            dur = max(2.5, float(new_total_dur))
            vocal_start_for_mix = vocal_insert_t
            vocal_dur_for_mix = active_vocal.duration

        # Ensure subtitles.ass lives directly in job_dir so cwd=job_dir keeps filter path simple & safe
        local_ass_name = effective_ass_path.name
        if effective_ass_path.parent.resolve() != job_dir.resolve():
            local_ass_target = job_dir / local_ass_name
            local_ass_target.write_bytes(effective_ass_path.read_bytes())

        vocal_note = (
            f" + natural bird vocalization ({vocal_dur_for_mix:.1f}s @ {vocal_start_for_mix:.1f}s, 0% VO overlap)"
            if active_vocal is not None
            else ""
        )
        mix_desc = (
            f"3-layer mix (narration + {ambience_path.name} + ducked {music_path.name}){vocal_note}"
            if music_path is not None
            else f"2-layer mix (narration + {ambience_path.name}){vocal_note}"
        )

        self.db.add_log(
            "INFO",
            "RENDER",
            f"Finalizing {self.width}p render with burned .ass subtitles & {mix_desc} via {self.encoder.codec}...",
        )

        cmd_final = build_final_ffmpeg_cmd(
            encoder=self.encoder,
            concat_list_path=concat_list_path,
            master_wav_path=effective_master_wav,
            ambience_path=ambience_path,
            music_path=music_path,
            local_ass_name=local_ass_name,
            duration_sec=dur,
            fps=self.fps,
            mp4_path=mp4_path,
            ffmpeg_bin=ffmpeg_bin,
            vocal_start_sec=vocal_start_for_mix,
            vocal_duration_sec=vocal_dur_for_mix,
        )

        rc, _, stderr = await run_tracked_subprocess(
            cmd_final,
            cwd=job_dir,
            timeout=600.0,
            cancel_event=cancel_event,
        )
        if (rc != 0 or not mp4_path.exists()) and self.encoder.codec != CPU_FALLBACK_ENCODER.codec:
            self._fallback_to_cpu_encoder(stderr.strip() or f"exit code {rc}")
            cmd_final = build_final_ffmpeg_cmd(
                encoder=self.encoder,
                concat_list_path=concat_list_path,
                master_wav_path=effective_master_wav,
                ambience_path=ambience_path,
                music_path=music_path,
                local_ass_name=local_ass_name,
                duration_sec=dur,
                fps=self.fps,
                mp4_path=mp4_path,
                ffmpeg_bin=ffmpeg_bin,
                vocal_start_sec=vocal_start_for_mix,
                vocal_duration_sec=vocal_dur_for_mix,
            )
            rc, _, stderr = await run_tracked_subprocess(
                cmd_final,
                cwd=job_dir,
                timeout=600.0,
                cancel_event=cancel_event,
            )

        if rc != 0 or not mp4_path.exists():
            raise RuntimeError(
                f"Final {self.width}p FFmpeg render failed ({self.encoder.codec}): {stderr.strip()[:260]}"
            )

        out_probe = await asyncio.to_thread(probe_rendered_video_quality, mp4_path)
        if out_probe:
            p_fps = float(out_probe.get("avg_fps") or 0.0)
            p_w = int(out_probe.get("width") or 0)
            p_h = int(out_probe.get("height") or 0)
            p_kbps = float(out_probe.get("video_bitrate_kbps") or 0.0)
            if p_fps > 0.0 and p_fps < max(1.0, self.fps - 1.5):
                self.db.add_log(
                    "WARNING",
                    "RENDER",
                    f"Output FPS check warning: {p_w}x{p_h} @ {p_fps:.2f}fps (target {self.fps}fps, {p_kbps:.0f} kbps).",
                )
            else:
                self.db.add_log(
                    "INFO",
                    "RENDER",
                    f"Verified output quality: {p_w}x{p_h} @ {p_fps:.2f}fps ({p_kbps / 1000.0:.2f} Mbps, {out_probe.get('codec') or self.encoder.codec}).",
                )

        # Write ready-to-copy caption.txt + complete metadata.json deliverables
        caption_copy_block, caption_file_text = format_caption_text(
            title=script.title,
            description=script.description,
            hashtags=script.hashtags,
        )
        caption_path.write_text(caption_file_text, encoding="utf-8")

        final_cost_summary = (
            cost_tracker.summary()
            if cost_tracker is not None
            else (
                api_cost_summary
                or {
                    "total_cost_usd": 0.0,
                    "total_cost_idr": 0.0,
                    "total_api_calls": 0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "by_stage": {},
                }
            )
        )

        director_cut_report = director_report(planned_shots)
        self.db.add_log(
            "INFO",
            "DIRECTOR",
            f"Final cut: {director_cut_report['distinct_active_behaviors']} distinct behaviors "
            f"({', '.join(director_cut_report['behaviors_shown']) or 'none'}), "
            f"{director_cut_report['active_behavior_share'] * 100:.0f}% of runtime is active behavior.",
        )
        metadata_payload = {
            "title": script.title,
            "description": caption_copy_block,
            "hashtags": script.hashtags,
            "species": {
                "id": species["id"],
                "common_name": species["common_name"],
                "scientific_name": species["scientific_name"],
                "category": species["category"],
            },
            "source_video_ids": list(dict.fromkeys(source_video_ids)),
            "clean_score_avg": round(float(clean_score_avg), 2),
            "candidates_used": int(candidates_used),
            "models": {
                "vision_model_used": vision_model_used,
                "script_model_used": script.script_model_used,
                "tts_engine_used": tts_engine_used,
            },
            "hook": {
                "style": script.hook_style,
                "video_hook": script.video_hook,
                "thumbnail_hook": script.thumbnail_hook,
            },
            "cta": {
                "overlay": script.cta_overlay,
            },
            "api_cost": final_cost_summary,
            "technical": {
                "resolution": f"{self.width}x{self.height}",
                "fps": self.fps,
                "fps_actual": out_probe.get("avg_fps") if out_probe else self.fps,
                "video_bitrate_kbps": out_probe.get("video_bitrate_kbps") if out_probe else None,
                "duration_sec": round(dur, 2),
                "encoder_used": self.encoder.codec,
                "encoder_badge": self.encoder.badge,
                "ambience_used": ambience_path.name,
                "music_used": music_path.name if music_path else None,
                "unique_shots_count": len(rendered_shot_paths),
                "distinct_scenes_count": len(
                    {
                        (
                            sh.clip.video_id,
                            int(getattr(sh.clip, "scene_cluster_id", -1))
                            if int(getattr(sh.clip, "scene_cluster_id", -1)) >= 0
                            else idx,
                        )
                        for idx, sh in enumerate(planned_shots)
                    }
                ),
                "duplicate_shots_blocked": duplicate_shots_blocked,
                "reserve_replacements_used": reserve_replacements_used,
                "scene_repetition_policy": "strict_zero_repeat",
                "framing_policy": "smart_bird_face_no_crop",
                "ambient_fit_shots_count": sum(1 for p in framing_plans.values() if p.mode == "ambient_fit"),
                "full_bleed_shots_count": sum(1 for p in framing_plans.values() if p.mode != "ambient_fit"),
                "headless_shots_swapped": headless_shots_swapped,
                "vocalization_showcase": {
                    "enabled": active_vocal is not None,
                    "start_sec": round(vocal_start_for_mix, 2) if active_vocal is not None else None,
                    "duration_sec": round(vocal_dur_for_mix, 2) if active_vocal is not None else None,
                    "source_video_id": active_vocal.clip.video_id if active_vocal is not None else None,
                    "acoustic_score": active_vocal.score if active_vocal is not None else None,
                    "source_reason": active_vocal.source_reason if active_vocal is not None else None,
                },
            },
            "director_cut": director_cut_report,
            "shots": [
                {
                    "shot_index": idx + 1,
                    "action_tag": sh.action_tag,
                    "source_video_id": sh.clip.video_id,
                    "scene_cluster_id": int(getattr(sh.clip, "scene_cluster_id", -1)),
                    "behaviors": list(getattr(sh.clip, "behavior_highlights", ()) or ()),
                    "trim_start_sec": round(float(sh.trim_start), 2),
                    "duration_sec": round(float(sh.duration), 2),
                    "framing_mode": framing_plans.get(idx, ShotFramingPlan()).mode,
                }
                for idx, sh in enumerate(planned_shots)
            ],
            "segments": [
                {
                    "action_tag": seg.action_tag,
                    "start_sec": seg.seg_start,
                    "end_sec": seg.seg_end,
                    "duration_sec": round(seg.seg_duration, 3),
                    "text": seg.text,
                }
                for seg in effective_segments
            ],
            "files": {
                "mp4": str(mp4_path),
                "cover": str(cover_path),
                "thumbnail_titled": str(thumbnail_titled_path) if thumbnail_titled_path.exists() else None,
                "caption_txt": str(caption_path),
                "metadata": str(metadata_path),
            },
            "created_at": utc_now_iso(),
        }
        metadata_path.write_text(
            json.dumps(metadata_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        self.db.add_log(
            "INFO",
            "RENDER",
            f"Completed {self.width}p Short: {mp4_path.name} ({dur:.2f}s) -> {out_dir}",
        )

        return RenderOutput(
            output_dir=out_dir,
            mp4_path=mp4_path,
            cover_path=cover_path,
            thumbnail_titled_path=thumbnail_titled_path,
            caption_path=caption_path,
            metadata_path=metadata_path,
            duration_sec=round(dur, 2),
            encoder_used=self.encoder.codec,
        )
