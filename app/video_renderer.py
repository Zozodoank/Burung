"""Ubuntu/Linux 1440p GPU auto-detect renderer (NVENC/VA-API/QSV/CPU), Audio-First sync, & cover extractor."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import subprocess
from dataclasses import dataclass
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
from app.db import DatabaseManager
from app.fonts import load_pil_font
from app.script_tts_engine import DocumentaryScript
from app.subtitle_engine import AlignedSegment
from app.youtube_scout import DownloadedClipSegment

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


class DirtyFootageRejectedError(RuntimeError):
    """Raised when Pass 1 zero-tolerance shot audit finds zero verified-clean shots."""


@dataclass(frozen=True)
class EncoderProfile:
    codec: str
    badge: str
    ffmpeg_args: tuple[str, ...]
    intermediate_args: tuple[str, ...] = ()
    global_input_args: tuple[str, ...] = ()
    vf_suffix: str = ""
    output_pix_fmt: Optional[str] = "yuv420p"

    def effective_intermediate_args(self) -> tuple[str, ...]:
        return self.intermediate_args if self.intermediate_args else self.ffmpeg_args


CPU_FALLBACK_ENCODER = EncoderProfile(
    codec="libx264",
    badge="CPU",
    ffmpeg_args=("-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "0"),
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
            ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"),
            intermediate_args=("-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", "17", "-b:v", "0"),
            output_pix_fmt="yuv420p",
        ),
        # Legacy NVENC preset fallback for older NVIDIA drivers / FFmpeg 4.4 builds on Ubuntu 22.04
        EncoderProfile(
            codec="h264_nvenc",
            badge="NVENC",
            ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "medium", "-rc", "vbr", "-cq", "19", "-b:v", "0"),
            intermediate_args=("-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "17", "-b:v", "0"),
            output_pix_fmt="yuv420p",
        ),
    ]

    if resolved_vaapi:
        candidates.append(
            EncoderProfile(
                codec="h264_vaapi",
                badge="VAAPI",
                ffmpeg_args=("-c:v", "h264_vaapi", "-profile:v", "high", "-level", "51", "-qp", "20"),
                intermediate_args=("-c:v", "h264_vaapi", "-profile:v", "high", "-level", "51", "-qp", "17"),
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
                ffmpeg_args=("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "20"),
                intermediate_args=("-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "18"),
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
                ffmpeg_args=("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "20"),
                intermediate_args=("-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "18"),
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
                ffmpeg_args=("-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "19", "-qp_p", "20"),
                intermediate_args=("-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "17", "-qp_p", "18"),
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


def detect_best_encoder(
    preferred_order: Optional[Sequence[str]] = None,
    *,
    target_resolution: tuple[int, int] = (1440, 2560),
    fps: int = 30,
) -> EncoderProfile:
    """Run a real 5-frame target-resolution FFmpeg encode to pick NVENC -> VAAPI -> QSV -> AMF -> x264."""
    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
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
        cmd = build_encoder_probe_cmd(
            profile,
            target_resolution=target_resolution,
            fps=fps,
            ffmpeg_bin=ffmpeg_bin,
        )
        try:
            proc = subprocess.run(cmd, **run_kwargs)
            if proc.returncode == 0:
                return profile
        except Exception:
            continue

    return CPU_FALLBACK_ENCODER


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


def plan_visual_shots(
    aligned_segments: Sequence[AlignedSegment],
    downloaded_clips: Sequence[DownloadedClipSegment],
) -> list[PlannedShot]:
    """Map Audio-First segment durations onto downloaded HD clips matching action_tag without repetition."""
    if not downloaded_clips:
        raise ValueError("No downloaded HD clips available for visual planning")

    # Track current playback cursor inside each downloaded clip so shots advance naturally
    clip_cursors: dict[int, float] = {
        idx: clip.local_start_sec for idx, clip in enumerate(downloaded_clips)
    }
    clip_use_counts: dict[int, int] = {idx: 0 for idx in range(len(downloaded_clips))}

    def _pick_clip_for_shot(action_tag: str, shot_dur: float) -> tuple[int, float]:
        # Priority 1: Matching action_tag with sufficient remaining unused footage
        ranked = sorted(
            range(len(downloaded_clips)),
            key=lambda i: (
                0 if downloaded_clips[i].action_tag == action_tag else 1,
                0 if (downloaded_clips[i].local_end_sec - clip_cursors[i]) >= shot_dur else 1,
                clip_use_counts[i],
                -downloaded_clips[i].visual_quality_score,
            ),
        )
        chosen_idx = ranked[0]
        clip = downloaded_clips[chosen_idx]
        cursor = clip_cursors[chosen_idx]

        # If remaining tail is shorter than shot_dur, seek to fresh tail or wrap cleanly to clip start
        if clip.local_end_sec - cursor < shot_dur:
            tail_start = max(clip.local_start_sec, clip.local_end_sec - shot_dur)
            cursor = tail_start if (tail_start > clip.local_start_sec and cursor > clip.local_start_sec) else clip.local_start_sec

        clip_cursors[chosen_idx] = min(clip.local_end_sec, cursor + shot_dur)
        clip_use_counts[chosen_idx] += 1
        return chosen_idx, round(cursor, 3)

    planned: list[PlannedShot] = []
    for seg_idx, seg in enumerate(aligned_segments):
        shot_durs = split_segment_into_shot_durations(seg.seg_duration)
        for sdur in shot_durs:
            c_idx, trim_start = _pick_clip_for_shot(seg.action_tag, sdur)
            planned.append(
                PlannedShot(
                    segment_index=seg_idx,
                    action_tag=seg.action_tag,
                    clip=downloaded_clips[c_idx],
                    trim_start=trim_start,
                    duration=sdur,
                )
            )

    return planned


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
) -> list[str]:
    """Build Pass 1 shot standardization FFmpeg command compatible with FFmpeg 4.4-8.x & VAAPI/NVENC/x264."""
    bin_path = ffmpeg_bin or resolve_binary_or_name("ffmpeg")
    vf_base = (
        f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':(iw-ow)/2:(ih-oh)/2,"
        f"scale={width}:{height}:flags=lanczos,"
        f"fps={fps},setsar=1,"
        f"eq=contrast=1.04:saturation=1.07:gamma=1.01"
    )
    vf_chain = f"{vf_base}{encoder.vf_suffix}" if encoder.vf_suffix else f"{vf_base},format=yuv420p"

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
        "-vf",
        vf_chain,
        *encoder.effective_intermediate_args(),
    ]
    if encoder.output_pix_fmt:
        cmd.extend(["-pix_fmt", encoder.output_pix_fmt])
    cmd.extend(["-r", str(fps), str(output_path)])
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
) -> list[str]:
    """Build Pass 2 final render FFmpeg command (subtitles + 2/3-layer audio mix + ducking + encoder)."""
    bin_path = ffmpeg_bin or resolve_binary_or_name("ffmpeg")
    dur = max(2.5, float(duration_sec))
    fade_out_start = max(0.5, dur - 2.0)
    escaped_ass = _escape_ffmpeg_filter_filename(local_ass_name)
    v_filter = f"[0:v]ass=filename='{escaped_ass}'{encoder.vf_suffix}[vout];"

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

    if music_path is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path.resolve())])
        filter_complex = (
            f"{v_filter}"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[narr_mix][narr_sc];"
            f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-27dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0[amb];"
            f"[3:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-23dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0[mus_raw];"
            f"[mus_raw][narr_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=450:makeup=1[mus_duck];"
            f"[narr_mix][amb][mus_duck]amix=inputs=3:duration=first:dropout_transition=2:normalize=0[aout]"
        )
    else:
        filter_complex = (
            f"{v_filter}"
            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[narr];"
            f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
            f"asetpts=PTS-STARTPTS,volume=-27dB,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={fade_out_start:.3f}:d=2.0[amb];"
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
        cancel_event: Optional[asyncio.Event] = None,
    ) -> RenderOutput:
        """Render standardized 1440x2560 video synced to audio segments, mix 2-3 audio layers, extract cover."""
        ffmpeg_bin = resolve_binary("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                "ffmpeg not found in PATH. Install it on Ubuntu via ./install_ubuntu.sh or: sudo apt install ffmpeg"
            )

        shots_dir = job_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)

        planned_shots = plan_visual_shots(aligned_segments, downloaded_clips)
        self.db.add_log(
            "INFO",
            "RENDER",
            f"Rendering {len(planned_shots)} Audio-First shots ({self.width}x{self.height} @ {self.fps}fps, -an)...",
        )

        rendered_shot_paths: list[Path] = []
        hook_shot_path: Optional[Path] = None
        hook_shot_dur: float = 4.0
        total_shots = len(planned_shots)

        for idx, shot in enumerate(planned_shots):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Render cancelled during shot standardization")

            shot_out = shots_dir / f"shot_{idx:03d}.mp4"
            clip_avail = max(0.5, shot.clip.local_end_sec - shot.trim_start)
            loop_input = clip_avail + 0.05 < shot.duration

            cmd = build_shot_ffmpeg_cmd(
                encoder=self.encoder,
                clip_path=shot.clip.file_path,
                trim_start=shot.trim_start,
                duration=shot.duration,
                loop_input=loop_input,
                width=self.width,
                height=self.height,
                fps=self.fps,
                output_path=shot_out,
                ffmpeg_bin=ffmpeg_bin,
            )
            rc, _, stderr = await run_tracked_subprocess(
                cmd,
                timeout=180.0,
                cancel_event=cancel_event,
            )
            if (rc != 0 or not shot_out.exists()) and self.encoder.codec != CPU_FALLBACK_ENCODER.codec:
                self._fallback_to_cpu_encoder(stderr.strip() or f"exit code {rc}")
                cmd = build_shot_ffmpeg_cmd(
                    encoder=self.encoder,
                    clip_path=shot.clip.file_path,
                    trim_start=shot.trim_start,
                    duration=shot.duration,
                    loop_input=loop_input,
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    output_path=shot_out,
                    ffmpeg_bin=ffmpeg_bin,
                )
                rc, _, stderr = await run_tracked_subprocess(
                    cmd,
                    timeout=180.0,
                    cancel_event=cancel_event,
                )

            if rc != 0 or not shot_out.exists():
                raise RuntimeError(
                    f"Shot {idx + 1} standardization failed ({self.encoder.codec}): {stderr.strip()[:220]}"
                )
            rendered_shot_paths.append(shot_out)

            if (idx + 1) == 1 or (idx + 1) % 3 == 0 or (idx + 1) == total_shots:
                self.db.add_log(
                    "INFO",
                    "RENDER",
                    f"Prepared shot {idx + 1}/{total_shots} ({shot.action_tag}, {shot.duration:.1f}s)...",
                )

            if hook_shot_path is None and shot.action_tag == "hook_behavior":
                hook_shot_path = shot_out
                hook_shot_dur = shot.duration

        # Final zero-tolerance shot gate BEFORE cover extraction and Pass 2 burn-in:
        # audit 3 frames (start/middle/end) of EVERY rendered shot so NO human face or source text can slip in.
        shot_durations = [s.duration for s in planned_shots]
        verified_clean_indices = list(range(len(rendered_shot_paths)))
        if vision_judge is not None and hasattr(vision_judge, "audit_rendered_shots"):
            shot_verdicts = await vision_judge.audit_rendered_shots(
                species=species,
                shot_paths=rendered_shot_paths,
                shot_durations=shot_durations,
                job_dir=job_dir,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                cost_tracker=cost_tracker,
            )
            verified_clean_indices = [i for i, (ok, _) in sorted(shot_verdicts.items()) if ok]
            dirty_entries = [(i, reason) for i, (ok, reason) in sorted(shot_verdicts.items()) if not ok]

            if dirty_entries:
                if not verified_clean_indices:
                    reasons_str = "; ".join(f"shot#{i + 1}:{r}" for i, r in dirty_entries[:4])
                    raise DirtyFootageRejectedError(
                        f"All {len(rendered_shot_paths)} rendered shots failed zero-leak human/text gate ({reasons_str})."
                    )

                self.db.add_log(
                    "WARNING",
                    "RENDER",
                    f"Zero-leak shot gate flagged {len(dirty_entries)}/{len(rendered_shot_paths)} shot(s) "
                    f"with human/text/artifact -> replacing automatically from {len(verified_clean_indices)} verified-clean shot(s)...",
                )
                donor_cursor = 0
                for d_idx, reason in dirty_entries:
                    # Pick a verified-clean donor shot that differs from adjacent neighbors when possible
                    donor_idx = verified_clean_indices[donor_cursor % len(verified_clean_indices)]
                    donor_cursor += 1
                    donor_path = rendered_shot_paths[donor_idx]
                    donor_dur = shot_durations[donor_idx]
                    target_dur = shot_durations[d_idx]
                    repl_out = shots_dir / f"shot_{d_idx:03d}_clean_repl.mp4"

                    repl_in: list[str] = []
                    if donor_dur + 0.05 < target_dur:
                        repl_in.extend(["-stream_loop", "-1"])
                    repl_in.extend(["-i", str(donor_path)])

                    repl_cmd: list[str] = [
                        ffmpeg_bin,
                        "-y",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        *self.encoder.global_input_args,
                        *repl_in,
                        "-t",
                        f"{target_dur:.3f}",
                        "-an",
                    ]
                    if self.encoder.vf_suffix:
                        repl_cmd.extend(["-vf", self.encoder.vf_suffix.lstrip(",")])
                    repl_cmd.extend(self.encoder.effective_intermediate_args())
                    if self.encoder.output_pix_fmt:
                        repl_cmd.extend(["-pix_fmt", self.encoder.output_pix_fmt])
                    repl_cmd.extend(["-r", str(self.fps), str(repl_out)])

                    r_rc, _, r_err = await run_tracked_subprocess(
                        repl_cmd,
                        timeout=120.0,
                        cancel_event=cancel_event,
                    )
                    if r_rc != 0 or not repl_out.exists():
                        # CPU fallback for replacement re-time
                        cpu_cmd = [
                            ffmpeg_bin,
                            "-y",
                            "-nostdin",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            *repl_in,
                            "-t",
                            f"{target_dur:.3f}",
                            "-an",
                            *CPU_FALLBACK_ENCODER.effective_intermediate_args(),
                            "-pix_fmt",
                            "yuv420p",
                            "-r",
                            str(self.fps),
                            str(repl_out),
                        ]
                        r_rc, _, r_err = await run_tracked_subprocess(
                            cpu_cmd,
                            timeout=120.0,
                            cancel_event=cancel_event,
                        )
                    if r_rc != 0 or not repl_out.exists():
                        raise RuntimeError(
                            f"Failed to replace dirty shot #{d_idx + 1}: {r_err.strip()[:160]}"
                        )

                    rendered_shot_paths[d_idx] = repl_out
                    self.db.add_log(
                        "INFO",
                        "RENDER",
                        f"Replaced dirty shot #{d_idx + 1} ({reason}) with verified-clean shot #{donor_idx + 1} ({target_dur:.1f}s).",
                    )
            else:
                self.db.add_log(
                    "INFO",
                    "VISION",
                    f"Final shot gate PASSED 100% ({len(rendered_shot_paths)}/{len(rendered_shot_paths)} shots clean: 0 humans, 0 source text).",
                )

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

        mp4_path = out_dir / f"{slug}_1440p.mp4"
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

        # Ensure subtitles.ass lives directly in job_dir so cwd=job_dir keeps filter path simple & safe
        local_ass_name = ass_path.name
        if ass_path.parent.resolve() != job_dir.resolve():
            local_ass_target = job_dir / local_ass_name
            local_ass_target.write_bytes(ass_path.read_bytes())

        dur = max(2.5, float(audio_duration_sec))
        mix_desc = (
            f"3-layer mix (narration + {ambience_path.name} + ducked {music_path.name})"
            if music_path is not None
            else f"2-layer mix (narration + {ambience_path.name})"
        )

        self.db.add_log(
            "INFO",
            "RENDER",
            f"Finalizing 1440p render with burned .ass subtitles & {mix_desc} via {self.encoder.codec}...",
        )

        cmd_final = build_final_ffmpeg_cmd(
            encoder=self.encoder,
            concat_list_path=concat_list_path,
            master_wav_path=master_wav_path,
            ambience_path=ambience_path,
            music_path=music_path,
            local_ass_name=local_ass_name,
            duration_sec=dur,
            fps=self.fps,
            mp4_path=mp4_path,
            ffmpeg_bin=ffmpeg_bin,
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
                master_wav_path=master_wav_path,
                ambience_path=ambience_path,
                music_path=music_path,
                local_ass_name=local_ass_name,
                duration_sec=dur,
                fps=self.fps,
                mp4_path=mp4_path,
                ffmpeg_bin=ffmpeg_bin,
            )
            rc, _, stderr = await run_tracked_subprocess(
                cmd_final,
                cwd=job_dir,
                timeout=600.0,
                cancel_event=cancel_event,
            )

        if rc != 0 or not mp4_path.exists():
            raise RuntimeError(
                f"Final 1440p FFmpeg render failed ({self.encoder.codec}): {stderr.strip()[:260]}"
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
                "duration_sec": round(dur, 2),
                "encoder_used": self.encoder.codec,
                "encoder_badge": self.encoder.badge,
                "ambience_used": ambience_path.name,
                "music_used": music_path.name if music_path else None,
            },
            "segments": [
                {
                    "action_tag": seg.action_tag,
                    "start_sec": seg.seg_start,
                    "end_sec": seg.seg_end,
                    "duration_sec": round(seg.seg_duration, 3),
                    "text": seg.text,
                }
                for seg in aligned_segments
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
            f"Completed 1440p Short: {mp4_path.name} ({dur:.2f}s) -> {out_dir}",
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
