"""Windows 1440p GPU auto-detect renderer, Audio-First visual sync, audio ducking, & cover extractor."""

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

from app import (
    AMBIENCE_DIR,
    CREATE_NO_WINDOW,
    MUSIC_DIR,
    OUTPUT_DIR,
    local_compact_date,
    run_tracked_subprocess,
    slugify,
    utc_now_iso,
)
from app.db import DatabaseManager
from app.script_tts_engine import DocumentaryScript
from app.subtitle_engine import AlignedSegment
from app.youtube_scout import DownloadedClipSegment

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


@dataclass(frozen=True)
class EncoderProfile:
    codec: str
    badge: str
    ffmpeg_args: tuple[str, ...]


ENCODER_CANDIDATES: list[EncoderProfile] = [
    EncoderProfile(
        codec="h264_nvenc",
        badge="NVENC",
        ffmpeg_args=("-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"),
    ),
    EncoderProfile(
        codec="h264_amf",
        badge="AMF",
        ffmpeg_args=("-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "19", "-qp_p", "20"),
    ),
    EncoderProfile(
        codec="h264_qsv",
        badge="QSV",
        ffmpeg_args=("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "20"),
    ),
    EncoderProfile(
        codec="libx264",
        badge="CPU",
        ffmpeg_args=("-c:v", "libx264", "-preset", "medium", "-crf", "19", "-threads", "0"),
    ),
]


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
    metadata_path: Path
    duration_sec: float
    encoder_used: str


def detect_best_windows_encoder(
    preferred_order: Optional[Sequence[str]] = None,
) -> EncoderProfile:
    """Run a real 1-second dummy FFmpeg encode to auto-detect NVENC -> AMF -> QSV -> x264."""
    by_codec = {e.codec: e for e in ENCODER_CANDIDATES}
    if preferred_order:
        profiles = [by_codec[c] for c in preferred_order if c in by_codec]
        for fallback in ENCODER_CANDIDATES:
            if fallback not in profiles:
                profiles.append(fallback)
    else:
        profiles = list(ENCODER_CANDIDATES)

    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    for profile in profiles:
        cmd = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30",
            "-t",
            "1",
            "-pix_fmt",
            "yuv420p",
            *profile.ffmpeg_args,
            "-f",
            "null",
            null_sink,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                return profile
        except Exception:
            continue

    return ENCODER_CANDIDATES[-1]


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


class VideoRenderer:
    """1440x2560 30fps Audio-First video renderer with Windows GPU auto-detection & audio ducking."""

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
        self.encoder: EncoderProfile = detect_best_windows_encoder(encoder_preference)
        self.db.add_log(
            "INFO",
            "RENDER",
            f"Hardware encoder selected: {self.encoder.codec} [{self.encoder.badge}] "
            f"({self.width}x{self.height} @ {self.fps}fps).",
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
        cancel_event: Optional[asyncio.Event] = None,
    ) -> RenderOutput:
        """Render standardized 1440x2560 video synced to audio segments, mix 2-3 audio layers, extract cover."""
        shots_dir = job_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)

        planned_shots = plan_visual_shots(aligned_segments, downloaded_clips)
        self.db.add_log(
            "INFO",
            "RENDER",
            f"Rendering {len(planned_shots)} Audio-First shots ({self.width}x{self.height} @ {self.fps}fps, -an)...",
        )

        # Standardize every shot cleanly to 1440x2560, 30fps, uniform subtle color grade, NO YouTube audio
        vf_standardize = (
            f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':(iw-ow)/2:(ih-oh)/2,"
            f"scale={self.width}:{self.height}:flags=lanczos,"
            f"fps={self.fps},setsar=1,"
            f"eq=contrast=1.04:saturation=1.07:gamma=1.01,"
            f"format=yuv420p"
        )

        rendered_shot_paths: list[Path] = []
        hook_shot_path: Optional[Path] = None
        hook_shot_dur: float = 4.0

        for idx, shot in enumerate(planned_shots):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Render cancelled during shot standardization")

            shot_out = shots_dir / f"shot_{idx:03d}.mp4"
            clip_avail = max(0.5, shot.clip.local_end_sec - shot.trim_start)

            # Use stream_loop only if a source clip is slightly shorter than required shot duration
            input_args: list[str] = []
            if clip_avail + 0.05 < shot.duration:
                input_args.extend(["-stream_loop", "-1"])
            input_args.extend(["-ss", f"{shot.trim_start:.3f}", "-i", str(shot.clip.file_path)])

            cmd = [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                *input_args,
                "-t",
                f"{shot.duration:.3f}",
                "-an",  # 100% strip original YouTube audio
                "-vf",
                vf_standardize,
                *self.encoder.ffmpeg_args,
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(self.fps),
                str(shot_out),
            ]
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

            if hook_shot_path is None and shot.action_tag == "hook_behavior":
                hook_shot_path = shot_out
                hook_shot_dur = shot.duration

        if hook_shot_path is None:
            hook_shot_path = rendered_shot_paths[0]
            hook_shot_dur = planned_shots[0].duration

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
        metadata_path = out_dir / "metadata.json"

        # Extract sharp 1440x2560 cover frame from hook_behavior BEFORE burning subtitles
        cover_seek = max(0.3, min(hook_shot_dur - 0.3, hook_shot_dur * 0.45))
        cover_cmd = [
            "ffmpeg",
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

        # Write FFmpeg concat list using forward slashes (safe on Windows)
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

        # Ensure subtitles.ass lives directly in job_dir so cwd=job_dir avoids Windows drive colon issues
        local_ass_name = ass_path.name
        if ass_path.parent.resolve() != job_dir.resolve():
            local_ass_target = job_dir / local_ass_name
            local_ass_target.write_bytes(ass_path.read_bytes())

        dur = max(2.5, float(audio_duration_sec))
        fade_out_start = max(0.5, dur - 2.0)

        cmd_final = [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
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
            cmd_final.extend(["-stream_loop", "-1", "-i", str(music_path.resolve())])
            filter_complex = (
                f"[0:v]ass=filename='{local_ass_name}'[vout];"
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
            mix_desc = f"3-layer mix (narration + {ambience_path.name} + ducked {music_path.name})"
        else:
            filter_complex = (
                f"[0:v]ass=filename='{local_ass_name}'[vout];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[narr];"
                f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{dur:.3f},"
                f"asetpts=PTS-STARTPTS,volume=-27dB,afade=t=in:st=0:d=1.5,"
                f"afade=t=out:st={fade_out_start:.3f}:d=2.0[amb];"
                f"[narr][amb]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            mix_desc = f"2-layer mix (narration + {ambience_path.name})"

        self.db.add_log(
            "INFO",
            "RENDER",
            f"Finalizing 1440p render with burned .ass subtitles & {mix_desc} via {self.encoder.codec}...",
        )

        cmd_final.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *self.encoder.ffmpeg_args,
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(self.fps),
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

        # Write complete metadata.json deliverable
        metadata_payload = {
            "title": script.title,
            "description": script.description,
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
            metadata_path=metadata_path,
            duration_sec=round(dur, 2),
            encoder_used=self.encoder.codec,
        )
