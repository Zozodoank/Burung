"""9:16 contact-sheet builder, Vision Pool evaluator, and complementary candidate accumulator."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import imagehash
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

from app import resolve_binary_or_name, run_tracked_subprocess, safe_cleanup
from app.cost_tracker import JobCostTracker
from app.db import DatabaseManager
from app.fonts import load_pil_font
from app.quota_guard import QuotaGuard

ACTION_TAGS: tuple[str, ...] = (
    "hook_behavior",
    "habitat_life",
    "physical_detail",
    "social_courtship",
    "foraging_ecology",
    "closing_shot",
)

ACTION_TAG_ALIASES: dict[str, str] = {
    "hook": "hook_behavior",
    "behavior": "hook_behavior",
    "opening": "hook_behavior",
    "habitat": "habitat_life",
    "environment": "habitat_life",
    "wild": "habitat_life",
    "detail": "physical_detail",
    "plumage": "physical_detail",
    "closeup": "physical_detail",
    "close_up": "physical_detail",
    "social": "social_courtship",
    "courtship": "social_courtship",
    "mating": "social_courtship",
    "display": "social_courtship",
    "foraging": "foraging_ecology",
    "feeding": "foraging_ecology",
    "hunting": "foraging_ecology",
    "ecology": "foraging_ecology",
    "closing": "closing_shot",
    "ending": "closing_shot",
    "outro": "closing_shot",
}


@dataclass
class UsableClip:
    video_id: str
    video_url: str
    video_duration: float
    start_sec: float
    end_sec: float
    action_tag: str
    visual_quality_score: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_url": self.video_url,
            "video_duration": self.video_duration,
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "duration": round(self.duration, 2),
            "action_tag": self.action_tag,
            "visual_quality_score": round(self.visual_quality_score, 2),
        }


@dataclass
class EvaluatedCandidate:
    index: int
    video_id: str
    video_url: str
    title: str
    duration_sec: float
    grid_path: Path
    grid_web_url: str
    clean_percentage: float
    usable_seconds: float
    reject_reasons: list[str]
    usable_clips: list[UsableClip]
    verdict: str
    vision_model_used: str
    accepted: bool = False


@dataclass
class AccumulationResult:
    passed: bool
    weighted_clean_percent: float
    total_usable_seconds: float
    accepted_candidates: list[EvaluatedCandidate] = field(default_factory=list)
    all_evaluated: list[EvaluatedCandidate] = field(default_factory=list)
    vision_models_used: list[str] = field(default_factory=list)
    summary_reason: str = ""

    @property
    def usable_clips(self) -> list[UsableClip]:
        clips: list[UsableClip] = []
        for cand in self.accepted_candidates:
            clips.extend(cand.usable_clips)
        return clips


@dataclass
class FrameAuditVerdict:
    index: int
    clean: bool
    has_human: bool = False
    has_text_or_graphic: bool = False
    has_bird: bool = True
    reason: str = ""


def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def is_blank_or_dark_frame(frame_path: Path) -> bool:
    """Fast local zero-cost check rejecting black fades, dark transition screens, or solid color cards."""
    try:
        with Image.open(frame_path) as img:
            gray = np.asarray(img.convert("L").resize((90, 160)), dtype=np.float32)
            mean_val = float(gray.mean())
            std_val = float(gray.std())
            return mean_val < 12.0 or std_val < 8.0
    except Exception:
        return True


def _load_badge_font(size: int = 20) -> ImageFont.ImageFont:
    """Load a crisp monospace/sans font on Ubuntu/Linux with safe scalable fallback."""
    return load_pil_font(size=size, style="mono_bold")


def _center_crop_9x16(rgb: Image.Image) -> Image.Image:
    w, h = rgb.size
    crop_w = int(h * 9 / 16)
    if crop_w <= w and crop_w > 0:
        left = max(0, (w - crop_w) // 2)
        return rgb.crop((left, 0, left + crop_w, h))
    crop_h = min(h, int(w * 16 / 9))
    top = max(0, (h - crop_h) // 2)
    return rgb.crop((0, top, w, top + crop_h))


def build_contact_sheet_9x16(
    frames: Sequence[tuple[float, Path]],
    output_path: Path,
    tile_size: Optional[tuple[int, int]] = None,
) -> tuple[Path, list[imagehash.ImageHash]]:
    """Center-crop 16 (4x4) or 25 (5x5) frames to 9:16 (1080x1920), draw [MM:SS] tags, and compute phashes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(frames) > 16:
        cols, rows = 5, 5
        tw, th = tile_size if tile_size is not None else (216, 384)
        badge_font_size = 16
    else:
        cols, rows = 4, 4
        tw, th = tile_size if tile_size is not None else (270, 480)
        badge_font_size = 20

    sheet = Image.new("RGB", (tw * cols, th * rows), color=(6, 8, 13))
    font = _load_badge_font(size=badge_font_size)
    hashes: list[imagehash.ImageHash] = []
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for idx in range(cols * rows):
        col = idx % cols
        row = idx // cols
        x0 = col * tw
        y0 = row * th

        if idx < len(frames) and frames[idx][1].exists():
            ts_sec, frame_path = frames[idx]
            try:
                with Image.open(frame_path) as img:
                    cropped = _center_crop_9x16(img.convert("RGB"))
                    hashes.append(imagehash.phash(cropped))
                    tile = cropped.resize((tw, th), resampling)
            except Exception:
                tile = Image.new("RGB", (tw, th), color=(13, 18, 31))
                ts_sec = frames[idx][0]

            draw = ImageDraw.Draw(tile)
            label = f"[{format_mmss(ts_sec)}]"
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            pad_x, pad_y = 6, 4
            draw.rectangle(
                [(4, 4), (4 + text_w + pad_x * 2, 4 + text_h + pad_y * 2)],
                fill=(6, 8, 13),
                outline=(0, 245, 212),
                width=2,
            )
            draw.text((4 + pad_x, 4 + pad_y - 1), label, fill=(241, 245, 249), font=font)
            draw.rectangle([(0, 0), (tw - 1, th - 1)], outline=(24, 38, 56), width=1)
            sheet.paste(tile, (x0, y0))
        else:
            blank = Image.new("RGB", (tw, th), color=(10, 14, 24))
            draw = ImageDraw.Draw(blank)
            draw.rectangle([(0, 0), (tw - 1, th - 1)], outline=(30, 41, 59), width=1)
            sheet.paste(blank, (x0, y0))

    sheet.save(output_path, format="JPEG", quality=88, optimize=True)
    return output_path, hashes


def build_audit_sheet_9x16(
    frame_paths: Sequence[Path],
    output_path: Path,
    tile_size: tuple[int, int] = (270, 480),
) -> Path:
    """Compose up to 16 pure 9:16 frames (4x4 reading-order grid) with ZERO drawn badges/text to prevent false positives."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tw, th = tile_size
    gap = 6
    count = len(frame_paths)
    cols = min(4, max(1, count))
    rows = max(1, min(4, (count + cols - 1) // cols))
    sheet_w = tw * cols + gap * (cols + 1)
    sheet_h = th * rows + gap * (rows + 1)
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(0, 0, 0))
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for idx in range(cols * rows):
        col = idx % cols
        row = idx // cols
        x0 = gap + col * (tw + gap)
        y0 = gap + row * (th + gap)

        if idx < count and frame_paths[idx].exists():
            try:
                with Image.open(frame_paths[idx]) as img:
                    cropped = _center_crop_9x16(img.convert("RGB"))
                    tile = cropped.resize((tw, th), resampling)
            except Exception:
                tile = Image.new("RGB", (tw, th), color=(0, 0, 0))
            sheet.paste(tile, (x0, y0))
        else:
            blank = Image.new("RGB", (tw, th), color=(0, 0, 0))
            sheet.paste(blank, (x0, y0))

    sheet.save(output_path, format="JPEG", quality=90, optimize=True)
    return output_path


def carve_clean_spans_from_verdicts(
    timestamps: Sequence[float],
    is_clean_flags: Sequence[bool],
    *,
    clip_start: float,
    clip_end: float,
    step_sec: float = 2.0,
    min_span_sec: float = 3.5,
    dirty_boundary_margin_sec: float = 0.65,
) -> list[tuple[float, float]]:
    """Carve strictly clean continuous [start, end] spans from dense per-frame verdicts with safety margins."""
    n = min(len(timestamps), len(is_clean_flags))
    if n == 0:
        return []

    spans: list[tuple[float, float]] = []
    half_step = step_sec / 2.0
    i = 0
    while i < n:
        if not is_clean_flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_clean_flags[j + 1]:
            j += 1

        left_dirty = i > 0 and not is_clean_flags[i - 1]
        right_dirty = j + 1 < n and not is_clean_flags[j + 1]

        # If adjacent to a dirty frame, keep boundary safely INSIDE the verified clean timestamp
        span_start = (
            timestamps[i] + dirty_boundary_margin_sec
            if left_dirty
            else max(clip_start, timestamps[i] - half_step)
        )
        span_end = (
            timestamps[j] - dirty_boundary_margin_sec
            if right_dirty
            else min(clip_end, timestamps[j] + half_step)
        )
        span_start = max(clip_start, span_start)
        span_end = min(clip_end, span_end)

        if span_end - span_start >= min_span_sec:
            spans.append((round(span_start, 3), round(span_end, 3)))
        i = j + 1

    return spans


def is_perceptual_duplicate(
    candidate_hashes: Sequence[imagehash.ImageHash],
    existing_hash_sets: Sequence[Sequence[imagehash.ImageHash]],
    max_hamming_distance: int = 8,
) -> bool:
    """Reject candidate if a majority of sampled frames match any prior candidate within Hamming <= 8."""
    if not candidate_hashes or not existing_hash_sets:
        return False

    majority_threshold = (len(candidate_hashes) // 2) + 1
    for prior_hashes in existing_hash_sets:
        if not prior_hashes:
            continue
        matched_frames = 0
        for h_new in candidate_hashes:
            if any((h_new - h_old) <= max_hamming_distance for h_old in prior_hashes):
                matched_frames += 1
        if matched_frames >= majority_threshold:
            return True
    return False


def compute_image_phash(frame_path: Path) -> Optional[imagehash.ImageHash]:
    """Compute 64-bit perceptual hash (phash) of a single frame JPEG."""
    try:
        with Image.open(frame_path) as img:
            return imagehash.phash(img.convert("RGB"))
    except Exception:
        return None


def is_shot_visually_duplicate(
    candidate_hashes: Sequence[imagehash.ImageHash],
    reference_hashes: Sequence[imagehash.ImageHash],
    *,
    frame_hamming: int = 8,
    strict_mid_hamming: int = 5,
) -> bool:
    """Return True if candidate shot visually duplicates reference shot (replayed B-roll / identical scene)."""
    if not candidate_hashes or not reference_hashes:
        return False

    cand_mid = candidate_hashes[len(candidate_hashes) // 2]
    if any((cand_mid - ref_h) <= strict_mid_hamming for ref_h in reference_hashes):
        return True

    matched = sum(
        1
        for ch in candidate_hashes
        if any((ch - rh) <= frame_hamming for rh in reference_hashes)
    )
    return matched >= min(2, len(candidate_hashes))


def find_duplicate_shot_indices(
    shot_phashes: dict[int, Sequence[imagehash.ImageHash]],
    *,
    frame_hamming: int = 8,
    strict_mid_hamming: int = 5,
) -> dict[int, int]:
    """Return {dup_shot_idx: original_shot_idx} for every shot visually duplicating an earlier kept shot."""
    kept: list[tuple[int, Sequence[imagehash.ImageHash]]] = []
    duplicates: dict[int, int] = {}
    for s_idx in sorted(shot_phashes.keys()):
        hashes = shot_phashes[s_idx]
        if not hashes:
            continue
        dup_of: Optional[int] = None
        for ref_idx, ref_hashes in kept:
            if is_shot_visually_duplicate(
                hashes,
                ref_hashes,
                frame_hamming=frame_hamming,
                strict_mid_hamming=strict_mid_hamming,
            ):
                dup_of = ref_idx
                break
        if dup_of is not None:
            duplicates[s_idx] = dup_of
        else:
            kept.append((s_idx, hashes))
    return duplicates


def filter_cross_clip_duplicate_frames(
    clip_frame_hashes: Sequence[Sequence[Optional[imagehash.ImageHash]]],
    clip_clean_flags: Sequence[Sequence[bool]],
    *,
    strict_hamming: int = 6,
) -> tuple[list[list[bool]], int]:
    """Mark clean frames in later clips as non-unique if they replay a frame from an earlier clip."""
    filtered_flags: list[list[bool]] = []
    prior_hashes: list[imagehash.ImageHash] = []
    dup_count = 0

    for hashes, flags in zip(clip_frame_hashes, clip_clean_flags):
        clip_out: list[bool] = []
        accepted_this_clip: list[imagehash.ImageHash] = []
        for h, is_clean in zip(hashes, flags):
            if not is_clean:
                clip_out.append(False)
                continue
            if h is not None and prior_hashes and any((h - prev_h) <= strict_hamming for prev_h in prior_hashes):
                clip_out.append(False)
                dup_count += 1
            else:
                clip_out.append(True)
                if h is not None:
                    accepted_this_clip.append(h)
        filtered_flags.append(clip_out)
        prior_hashes.extend(accepted_this_clip)

    return filtered_flags, dup_count


def normalize_action_tag(tag: str) -> str:
    cleaned = (tag or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ACTION_TAGS:
        return cleaned
    for key, mapped in ACTION_TAG_ALIASES.items():
        if key in cleaned:
            return mapped
    return "habitat_life"


def sanitize_vision_payload(
    raw_data: dict[str, Any],
    *,
    video_id: str,
    video_url: str,
    video_duration: float,
    min_continuous_clip_sec: float = 3.5,
) -> tuple[float, list[str], list[UsableClip]]:
    """Validate and clamp Gemini Vision JSON output, enforcing >= 3.5s continuous clips."""
    raw_pct = raw_data.get("clean_percentage", 0.0)
    try:
        if isinstance(raw_pct, str):
            raw_pct = raw_pct.strip().rstrip("%").strip()
        clean_pct = float(raw_pct or 0.0)
    except (TypeError, ValueError):
        clean_pct = 0.0
    clean_pct = max(0.0, min(100.0, clean_pct))

    raw_reasons = raw_data.get("reject_reasons", [])
    reject_reasons = (
        [str(r).strip() for r in raw_reasons if str(r).strip()]
        if isinstance(raw_reasons, list)
        else []
    )

    raw_clips = raw_data.get("usable_clips", [])
    parsed: list[UsableClip] = []
    if isinstance(raw_clips, list):
        for item in raw_clips:
            if not isinstance(item, dict):
                continue
            try:
                start_sec = float(item.get("start_sec", 0.0))
                end_sec = float(item.get("end_sec", 0.0))
            except (TypeError, ValueError):
                continue

            start_sec = max(0.0, min(video_duration, start_sec))
            end_sec = max(0.0, min(video_duration, end_sec))
            if end_sec - start_sec < min_continuous_clip_sec:
                continue

            action_tag = normalize_action_tag(str(item.get("action_tag", "habitat_life")))
            try:
                quality = float(item.get("visual_quality_score", 7.5))
            except (TypeError, ValueError):
                quality = 7.5
            quality = max(1.0, min(10.0, quality))

            parsed.append(
                UsableClip(
                    video_id=video_id,
                    video_url=video_url,
                    video_duration=video_duration,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    action_tag=action_tag,
                    visual_quality_score=quality,
                )
            )

    # Sort and de-overlap so usable_seconds accurately reflects unique timeline coverage
    parsed.sort(key=lambda c: (c.start_sec, -c.visual_quality_score))
    non_overlapping: list[UsableClip] = []
    for clip in parsed:
        if not non_overlapping:
            non_overlapping.append(clip)
            continue
        prev = non_overlapping[-1]
        if clip.start_sec < prev.end_sec:
            trimmed_start = prev.end_sec
            if clip.end_sec - trimmed_start >= min_continuous_clip_sec:
                non_overlapping.append(
                    UsableClip(
                        video_id=clip.video_id,
                        video_url=clip.video_url,
                        video_duration=clip.video_duration,
                        start_sec=trimmed_start,
                        end_sec=clip.end_sec,
                        action_tag=clip.action_tag,
                        visual_quality_score=clip.visual_quality_score,
                    )
                )
        else:
            non_overlapping.append(clip)

    return clean_pct, reject_reasons, non_overlapping


class VisionJudge:
    """Evaluates 4x4 9:16 contact sheets via Gemini Vision Pool and accumulates clean footage."""

    def __init__(self, db: DatabaseManager, quota_guard: QuotaGuard) -> None:
        self.db = db
        self.quota_guard = quota_guard

    @property
    def min_source_video_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_source_video_duration_sec", 150.0))

    @property
    def max_source_video_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("max_source_video_duration_sec", 900.0))

    @property
    def min_clean_percent(self) -> float:
        return float(self.quota_guard.settings.get("min_clean_percent", 50))

    @property
    def min_continuous_clip_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_continuous_clip_sec", 3.5))

    @property
    def target_clean_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("target_clean_duration_sec", 110))

    @property
    def max_download_footage_sec(self) -> float:
        return float(self.quota_guard.settings.get("max_download_footage_sec", 180.0))

    @property
    def min_candidate_contribution_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_candidate_contribution_sec", 20.0))

    @property
    def min_verified_clean_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_verified_clean_sec", 70.0))

    @property
    def min_output_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_output_duration_sec", 55.0))

    @property
    def target_output_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("target_output_duration_sec", 80.0))

    @property
    def max_output_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("max_output_duration_sec", 84.0))

    @property
    def unique_footage_reserve_ratio(self) -> float:
        return float(self.quota_guard.settings.get("unique_footage_reserve_ratio", 0.78))

    @property
    def max_candidates_per_species(self) -> int:
        return int(self.quota_guard.settings.get("max_candidates_per_species", 4))

    def _build_vision_prompt(
        self,
        species: dict[str, Any],
        video_title: str,
        video_duration: float,
        sampled_timestamps: Sequence[float],
    ) -> str:
        ts_summary = ", ".join(f"{t:.1f}s ({format_mmss(t)})" for t in sampled_timestamps)
        tags_str = ", ".join(ACTION_TAGS)
        grid_desc = f"5x5 ({len(sampled_timestamps)} panels)" if len(sampled_timestamps) > 16 else f"4x4 ({len(sampled_timestamps)} panels)"
        return (
            f"You are an ULTRA-STRICT ZERO-TOLERANCE BBC Earth 9:16 vertical wildlife footage inspector.\n"
            f"Target wild species: {species['common_name']} ({species['scientific_name']}, category: {species['category']}).\n"
            f"Source video title: {video_title}\n"
            f"Total video duration: {video_duration:.1f} seconds.\n"
            f"This {grid_desc} contact sheet shows center-cropped 9:16 vertical panels taken evenly across the video "
            f"at timestamps: {ts_summary}.\n\n"
            f"ABSOLUTE ZERO-TOLERANCE REJECTION RULES (REJECT ANY PANEL WITH EVEN A TINY TRACE OF):\n"
            f"1. HUMANS: ANY human face, partial face, presenter, wildlife photographer, host, hat, hand, finger, arm, shoulder, body, clothing, camera strap, or person in the background.\n"
            f"2. TEXT / GRAPHICS / OVERLAYS: ANY hardcoded text, letters, numbers, captions, subtitles, title cards, lower-third bars, channel logos, watermarks, subscribe icons, timestamps, maps, diagrams, OR audio waveform / equalizer / spectrum visualizer bars ANYWHERE in the 9:16 frame (ignore ONLY our own cyan top-left [MM:SS] stamp).\n"
            f"3. CAPTIVITY / ARTIFICIAL: Metal cages, wire mesh, aviary netting, fences, metal poles/stakes, concrete enclosures, feeding bowls/dishes, zoos, buildings, patios, or domestic backyard/farm yards.\n"
            f"4. NON-BIRD / DEFECTIVE: Black screens, fade-to-black, solid cards, coins/objects, empty leaves/forest with NO bird visible, wrong species, bird severely cut off, split-screens, borders, or heavy motion blur.\n\n"
            f"STRICT TIMELINE RULES:\n"
            f"- If a persistent watermark, text overlay, or audio waveform bar appears across >= 25% of panels, set clean_percentage to 0 and usable_clips to [].\n"
            f"- NEVER bridge across a dirty panel! Only output [start_sec, end_sec] spans tightly between CONSECUTIVE clean panels that BOTH clearly show the target wild bird with ZERO humans and ZERO text/graphics.\n\n"
            f"OUTPUT RULES (STRICT JSON ONLY):\n"
            f"- clean_percentage: number 0..100 representing exact percentage of panels that are 100% clean wild 9:16 footage of {species['common_name']}.\n"
            f"- reject_reasons: array of short strings explaining every rejected panel (empty list if 100% clean).\n"
            f"- usable_clips: array of continuous clean timestamp spans where each clip MUST satisfy:\n"
            f"    * end_sec - start_sec >= {self.min_continuous_clip_sec:.1f} seconds\n"
            f"    * 0 <= start_sec < end_sec <= {video_duration:.1f}\n"
            f"    * action_tag MUST be one of: {tags_str}\n"
            f"    * visual_quality_score: number 1.0..10.0\n"
            f"Return JSON object with exact keys: clean_percentage, reject_reasons, usable_clips."
        )

    async def evaluate_contact_sheet(
        self,
        *,
        species: dict[str, Any],
        candidate_index: int,
        video_id: str,
        video_url: str,
        video_title: str,
        video_duration: float,
        grid_path: Path,
        grid_web_url: str,
        sampled_timestamps: Sequence[float],
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> EvaluatedCandidate:
        """Send 4x4 9:16 contact sheet to Vision Pool via QuotaGuard and validate response."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        prompt = self._build_vision_prompt(species, video_title, video_duration, sampled_timestamps)
        image_bytes = grid_path.read_bytes()
        client = genai.Client(api_key=api_key)

        def _call(model_id: str) -> tuple[dict[str, Any], Any]:
            response = client.models.generate_content(
                model=model_id,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.15,
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise ValueError("Empty JSON response from Gemini Vision")
            return json.loads(raw_text), response

        (raw_payload, raw_response), model_used = await self.quota_guard.execute_with_routing(
            "vision",
            _call,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
        )

        if cost_tracker is not None:
            v_cost = cost_tracker.record_response(
                stage="vision",
                model_id=model_used,
                response=raw_response,
                note=f"candidate#{candidate_index}:{video_id}",
            )
            self.db.add_log(
                "INFO",
                "COST",
                f"Vision API [{model_used}] cand#{candidate_index}: ${v_cost.total_cost_usd:.5f} "
                f"(~Rp {int(round(v_cost.total_cost_idr)):,}) [{v_cost.input_tokens:,} in / "
                f"{v_cost.text_output_tokens + v_cost.thoughts_tokens:,} out].",
            )

        clean_pct, reject_reasons, usable_clips = sanitize_vision_payload(
            raw_payload if isinstance(raw_payload, dict) else {},
            video_id=video_id,
            video_url=video_url,
            video_duration=video_duration,
            min_continuous_clip_sec=self.min_continuous_clip_sec,
        )
        usable_sec = round(sum(c.duration for c in usable_clips), 2)

        self.db.add_log(
            "INFO",
            "VISION",
            f"Candidate #{candidate_index} [{video_id}] via {model_used}: "
            f"{clean_pct:.1f}% clean | {usable_sec:.1f}s usable ({len(usable_clips)} clip(s)).",
        )

        return EvaluatedCandidate(
            index=candidate_index,
            video_id=video_id,
            video_url=video_url,
            title=video_title,
            duration_sec=video_duration,
            grid_path=grid_path,
            grid_web_url=grid_web_url,
            clean_percentage=clean_pct,
            usable_seconds=usable_sec,
            reject_reasons=reject_reasons,
            usable_clips=usable_clips,
            verdict="rejected",
            vision_model_used=model_used,
            accepted=False,
        )

    def evaluate_accumulation(
        self,
        evaluated: Sequence[EvaluatedCandidate],
    ) -> AccumulationResult:
        """Compute direct-pass or complementary multi-candidate accumulation status."""
        if not evaluated:
            return AccumulationResult(
                passed=False,
                weighted_clean_percent=0.0,
                total_usable_seconds=0.0,
                summary_reason="No candidates evaluated.",
            )

        models_used = list(dict.fromkeys(c.vision_model_used for c in evaluated if c.vision_model_used))

        # Rule 1: Direct pass on Candidate #1 if clean >= min_clean_percent AND usable >= target_clean_duration_sec
        first = evaluated[0]
        if (
            len(evaluated) == 1
            and first.clean_percentage >= self.min_clean_percent
            and first.usable_seconds >= self.target_clean_duration_sec
        ):
            first.accepted = True
            first.verdict = "approved"
            return AccumulationResult(
                passed=True,
                weighted_clean_percent=round(first.clean_percentage, 2),
                total_usable_seconds=round(first.usable_seconds, 2),
                accepted_candidates=[first],
                all_evaluated=list(evaluated),
                vision_models_used=models_used,
                summary_reason="Direct pass on Candidate #1.",
            )

        # Rule 2: Complementary accumulation of candidates contributing >= min_candidate_contribution_sec
        contributors = [
            c
            for c in evaluated
            if c.usable_seconds >= self.min_candidate_contribution_sec and c.clean_percentage > 0.0
        ]
        if not contributors:
            return AccumulationResult(
                passed=False,
                weighted_clean_percent=0.0,
                total_usable_seconds=0.0,
                accepted_candidates=[],
                all_evaluated=list(evaluated),
                vision_models_used=models_used,
                summary_reason=(
                    f"No candidate contributed >= {self.min_candidate_contribution_sec:.0f}s "
                    f"of valid clean 9:16 footage."
                ),
            )

        # Prefer highest-cleanliness subset if needed so a dirty candidate doesn't drag average below 50%
        selected = list(contributors)
        total_sec, weighted_clean = self._weighted_metrics(selected)

        if total_sec >= self.target_clean_duration_sec and weighted_clean < self.min_clean_percent:
            ranked = sorted(contributors, key=lambda c: c.clean_percentage, reverse=True)
            subset: list[EvaluatedCandidate] = []
            for cand in ranked:
                subset.append(cand)
                s_sec, s_clean = self._weighted_metrics(subset)
                if s_sec >= self.target_clean_duration_sec and s_clean >= self.min_clean_percent:
                    selected = subset
                    total_sec, weighted_clean = s_sec, s_clean
                    break

        passed = (
            total_sec >= self.target_clean_duration_sec
            and weighted_clean >= self.min_clean_percent
        )

        selected_ids = {c.video_id for c in selected}
        for cand in evaluated:
            if cand.video_id in selected_ids:
                cand.accepted = True
                cand.verdict = "approved" if (passed and len(selected) == 1) else "partial_used"
            else:
                cand.accepted = False
                cand.verdict = "rejected"

        reason = (
            f"Passed via {len(selected)} candidate(s): {weighted_clean:.1f}% weighted clean / {total_sec:.1f}s."
            if passed
            else f"Accumulated {weighted_clean:.1f}% clean / {total_sec:.1f}s "
            f"(need >= {self.min_clean_percent:.0f}% and >= {self.target_clean_duration_sec:.0f}s)."
        )

        return AccumulationResult(
            passed=passed,
            weighted_clean_percent=round(weighted_clean, 2),
            total_usable_seconds=round(total_sec, 2),
            accepted_candidates=selected,
            all_evaluated=list(evaluated),
            vision_models_used=models_used,
            summary_reason=reason,
        )

    @staticmethod
    def _weighted_metrics(candidates: Sequence[EvaluatedCandidate]) -> tuple[float, float]:
        total_sec = sum(c.usable_seconds for c in candidates)
        if total_sec <= 0:
            return 0.0, 0.0
        weighted_sum = sum(c.clean_percentage * c.usable_seconds for c in candidates)
        return total_sec, weighted_sum / total_sec

    def _build_tile_audit_prompt(
        self,
        species: dict[str, Any],
        tile_count: int,
    ) -> str:
        cols = min(4, max(1, tile_count))
        rows = max(1, min(4, (tile_count + cols - 1) // cols))
        row_map_parts: list[str] = []
        for r in range(rows):
            start_n = r * cols + 1
            end_n = min(tile_count, (r + 1) * cols)
            if start_n <= end_n:
                nums = ",".join(str(n) for n in range(start_n, end_n + 1))
                row_map_parts.append(f"Row {r + 1} = {nums}")
        row_map = "; ".join(row_map_parts)

        return (
            f"You are a ZERO-TOLERANCE quality gate auditing a {cols}-column x {rows}-row grid of {tile_count} vertical 9:16 video frames "
            f"separated by thin black grid lines (tiles 1 to {tile_count} strictly in reading order: {row_map}) "
            f"for a wild bird documentary about {species['common_name']} ({species['scientific_name']}).\n\n"
            f"IMPORTANT: There are NO badges, numbers, timestamps, or labels added by us onto any tile — "
            f"ANY text, letters, numbers, captions, logos, watermarks, badges, or graphics visible anywhere inside a tile "
            f"belong to the source video and MUST set has_text_or_graphic = true and clean = false.\n"
            f"Inspect EVERY single tile 1..{tile_count} independently and VERY carefully:\n"
            f"- has_human = true if there is ANY human face, partial face, eye/mouth/ear, person, presenter, "
            f"wildlife photographer, hat, hand, arm, shoulder, shirt/clothing, camera strap, or human silhouette ANYWHERE in the tile.\n"
            f"- has_text_or_graphic = true if there is ANY text, letters, words, numbers, hardcoded subtitles, captions, "
            f"lower-third titles, channel logos, watermarks, subscribe badges, timestamps, coins, maps, diagrams, "
            f"split-screen borders, OR audio waveform / equalizer / spectrum visualizer bars ANYWHERE in the tile.\n"
            f"- has_bird = true ONLY if a real wild bird (not a coin, object, empty foliage, or black screen) is clearly visible "
            f"in natural wild habitat (NOT in a metal cage, wire mesh, aviary, feeding bowl, or domestic farm yard).\n"
            f"- clean = true ONLY if has_human is false AND has_text_or_graphic is false AND has_bird is true AND the frame is sharp/usable.\n"
            f"- When in ANY doubt at all, set clean = false.\n\n"
            f"Return STRICT JSON object with key 'tiles' containing an object for EVERY tile from 1 to {tile_count}:\n"
            f'{{"tiles": [{{"tile": 1, "clean": true, "has_human": false, "has_text_or_graphic": false, "has_bird": true, "reason": ""}}]}}'
        )

    @staticmethod
    def parse_tile_audit_payload(
        raw_payload: Any,
        tile_count: int,
    ) -> list[FrameAuditVerdict]:
        """Fail-closed parser: every tile must explicitly pass all zero-tolerance checks."""
        by_tile: dict[int, dict[str, Any]] = {}
        if isinstance(raw_payload, dict):
            raw_tiles = raw_payload.get("tiles", [])
        elif isinstance(raw_payload, list):
            raw_tiles = raw_payload
        else:
            raw_tiles = []
        if isinstance(raw_tiles, list):
            for item in raw_tiles:
                if not isinstance(item, dict):
                    continue
                try:
                    t_idx = int(str(item.get("tile", "")).lstrip("#").strip())
                except (TypeError, ValueError):
                    continue
                if 1 <= t_idx <= tile_count:
                    by_tile[t_idx] = item

        verdicts: list[FrameAuditVerdict] = []
        for t_num in range(1, tile_count + 1):
            item = by_tile.get(t_num)
            if item is None:
                verdicts.append(
                    FrameAuditVerdict(
                        index=t_num - 1,
                        clean=False,
                        has_bird=False,
                        reason="unverified_missing_tile",
                    )
                )
                continue

            has_human = bool(item.get("has_human", False))
            has_text = bool(item.get("has_text_or_graphic", False))
            has_bird = bool(item.get("has_bird", False))
            declared_clean = bool(item.get("clean", False))
            is_clean = declared_clean and (not has_human) and (not has_text) and has_bird

            reason = str(item.get("reason") or "").strip()
            if not is_clean and not reason:
                tags = []
                if has_human:
                    tags.append("human")
                if has_text:
                    tags.append("text_or_graphic")
                if not has_bird:
                    tags.append("no_wild_bird")
                reason = ",".join(tags) or "rejected_quality"

            verdicts.append(
                FrameAuditVerdict(
                    index=t_num - 1,
                    clean=is_clean,
                    has_human=has_human,
                    has_text_or_graphic=has_text,
                    has_bird=has_bird,
                    reason=reason,
                )
            )
        return verdicts

    async def audit_frames_zero_tolerance(
        self,
        *,
        species: dict[str, Any],
        frame_paths: Sequence[Path],
        work_dir: Path,
        audit_label: str = "audit",
        batch_size: int = 16,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> list[FrameAuditVerdict]:
        """Run local blank/dark filter + batched 4x4 fail-closed Gemini Vision audit across all frames."""
        total = len(frame_paths)
        if total == 0:
            return []

        results: list[Optional[FrameAuditVerdict]] = [None] * total
        pending_indices: list[int] = []

        # Local zero-cost pass: reject missing or solid-black/blank transition frames immediately
        for idx, fp in enumerate(frame_paths):
            if not fp.exists() or await asyncio.to_thread(is_blank_or_dark_frame, fp):
                results[idx] = FrameAuditVerdict(
                    index=idx,
                    clean=False,
                    has_bird=False,
                    reason="blank_or_black_frame",
                )
            else:
                pending_indices.append(idx)

        if not pending_indices:
            return [r for r in results if r is not None]

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        client = genai.Client(api_key=api_key)
        work_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, min(16, int(batch_size)))

        for b_num, offset in enumerate(range(0, len(pending_indices), step), start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Frame audit cancelled")

            chunk_indices = pending_indices[offset : offset + step]
            chunk_paths = [frame_paths[i] for i in chunk_indices]
            sheet_path = work_dir / f"{audit_label}_sheet_{b_num:02d}.jpg"
            await asyncio.to_thread(build_audit_sheet_9x16, chunk_paths, sheet_path)

            prompt = self._build_tile_audit_prompt(species, len(chunk_paths))
            image_bytes = sheet_path.read_bytes()

            def _call(model_id: str) -> tuple[dict[str, Any], Any]:
                response = client.models.generate_content(
                    model=model_id,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty JSON response from Vision tile audit")
                return json.loads(raw_text), response

            (raw_payload, raw_response), model_used = await self.quota_guard.execute_with_routing(
                "vision",
                _call,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
            )

            if cost_tracker is not None:
                c_cost = cost_tracker.record_response(
                    stage="vision",
                    model_id=model_used,
                    response=raw_response,
                    note=f"{audit_label}_batch#{b_num}({len(chunk_paths)}f)",
                )
                self.db.add_log(
                    "INFO",
                    "COST",
                    f"Vision Audit [{audit_label} #{b_num}, {model_used}]: ${c_cost.total_cost_usd:.5f} "
                    f"(~Rp {int(round(c_cost.total_cost_idr)):,}) [{c_cost.input_tokens:,} in / "
                    f"{c_cost.text_output_tokens + c_cost.thoughts_tokens:,} out].",
                )

            parsed = self.parse_tile_audit_payload(raw_payload, len(chunk_paths))
            for local_i, orig_idx in enumerate(chunk_indices):
                v = parsed[local_i]
                results[orig_idx] = FrameAuditVerdict(
                    index=orig_idx,
                    clean=v.clean,
                    has_human=v.has_human,
                    has_text_or_graphic=v.has_text_or_graphic,
                    has_bird=v.has_bird,
                    reason=v.reason,
                )

        return [
            r
            if r is not None
            else FrameAuditVerdict(index=i, clean=False, has_bird=False, reason="unverified")
            for i, r in enumerate(results)
        ]

    async def scrub_downloaded_clips(
        self,
        *,
        species: dict[str, Any],
        downloaded_clips: Sequence[Any],
        job_dir: Path,
        sample_step_sec: float = 2.0,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> list[Any]:
        """Densely sample EVERY downloaded HD clip (every 2.0s in 9:16) and carve out ONLY clean spans."""
        if not downloaded_clips:
            return []

        from app.youtube_scout import DownloadedClipSegment

        scrub_dir = job_dir / "scrub_audit"
        scrub_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = resolve_binary_or_name("ffmpeg")
        step = max(1.0, float(sample_step_sec))

        # Extract 9:16 frames across every downloaded clip in 1 fast FFmpeg pass per clip
        all_frame_paths: list[Path] = []
        clip_frame_meta: list[tuple[int, list[tuple[float, int]]]] = []

        for c_idx, clip in enumerate(downloaded_clips):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Clip scrubbing cancelled")

            c_dir = scrub_dir / f"clip_{c_idx:02d}"
            c_dir.mkdir(parents=True, exist_ok=True)
            span_dur = max(0.0, float(clip.local_end_sec) - float(clip.local_start_sec))
            if span_dur < 3.0:
                continue

            cmd = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{clip.local_start_sec:.3f}",
                "-t",
                f"{span_dur:.3f}",
                "-i",
                str(clip.file_path),
                "-vf",
                f"fps=1/{step:.2f},crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':(iw-ow)/2:(ih-oh)/2,scale=270:480:flags=bilinear",
                "-q:v",
                "3",
                str(c_dir / "f_%04d.jpg"),
            ]
            rc, _, _ = await run_tracked_subprocess(
                cmd,
                timeout=90.0,
                cancel_event=cancel_event,
            )
            extracted = sorted(c_dir.glob("f_*.jpg"))
            if rc != 0 or not extracted:
                continue

            entries: list[tuple[float, int]] = []
            for k, fp in enumerate(extracted):
                ts = min(clip.local_end_sec, clip.local_start_sec + (k + 0.5) * step)
                global_idx = len(all_frame_paths)
                all_frame_paths.append(fp)
                entries.append((round(ts, 3), global_idx))
            clip_frame_meta.append((c_idx, entries))

        if not all_frame_paths:
            return []

        self.db.add_log(
            "INFO",
            "VISION",
            f"Zero-tolerance dense scrub: auditing {len(all_frame_paths)} 9:16 frames (every {step:.1f}s) "
            f"across {len(clip_frame_meta)} downloaded HD clip(s)...",
        )

        verdicts = await self.audit_frames_zero_tolerance(
            species=species,
            frame_paths=all_frame_paths,
            work_dir=scrub_dir,
            audit_label="hd_scrub",
            batch_size=16,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
            cost_tracker=cost_tracker,
        )

        dirty_humans = sum(1 for v in verdicts if v.has_human)
        dirty_text = sum(1 for v in verdicts if v.has_text_or_graphic)
        dirty_total = sum(1 for v in verdicts if not v.clean)

        # Compute phashes for all clean frames before cleanup so replayed B-roll across clips is stripped early
        def _hash_clean_clips() -> tuple[list[list[Optional[imagehash.ImageHash]]], list[list[bool]]]:
            per_clip_hashes: list[list[Optional[imagehash.ImageHash]]] = []
            per_clip_flags: list[list[bool]] = []
            for _, entries in clip_frame_meta:
                c_hashes: list[Optional[imagehash.ImageHash]] = []
                c_flags: list[bool] = []
                for _, g_idx in entries:
                    is_c = verdicts[g_idx].clean
                    c_flags.append(is_c)
                    c_hashes.append(compute_image_phash(all_frame_paths[g_idx]) if is_c else None)
                per_clip_hashes.append(c_hashes)
                per_clip_flags.append(c_flags)
            return per_clip_hashes, per_clip_flags

        per_clip_hashes, per_clip_flags = await asyncio.to_thread(_hash_clean_clips)
        deduped_flags, cross_clip_dups = filter_cross_clip_duplicate_frames(
            per_clip_hashes,
            per_clip_flags,
            strict_hamming=6,
        )

        cleaned_segments: list[DownloadedClipSegment] = []
        for (c_idx, entries), flags in zip(clip_frame_meta, deduped_flags):
            clip = downloaded_clips[c_idx]
            timestamps = [ts for ts, _ in entries]

            clean_spans = carve_clean_spans_from_verdicts(
                timestamps,
                flags,
                clip_start=float(clip.local_start_sec),
                clip_end=float(clip.local_end_sec),
                step_sec=step,
                min_span_sec=self.min_continuous_clip_sec,
                dirty_boundary_margin_sec=0.65,
            )
            for sp_start, sp_end in clean_spans:
                cleaned_segments.append(
                    DownloadedClipSegment(
                        file_path=clip.file_path,
                        video_id=clip.video_id,
                        action_tag=clip.action_tag,
                        visual_quality_score=clip.visual_quality_score,
                        local_start_sec=sp_start,
                        local_end_sec=sp_end,
                        source_start_sec=clip.source_start_sec + (sp_start - clip.local_start_sec),
                        source_end_sec=clip.source_start_sec + (sp_end - clip.local_start_sec),
                    )
                )

        safe_cleanup(scrub_dir)
        clean_total_sec = sum(c.duration for c in cleaned_segments)
        self.db.add_log(
            "INFO" if clean_total_sec >= self.min_verified_clean_sec else "WARNING",
            "VISION",
            f"Dense scrub complete: rejected {dirty_total}/{len(verdicts)} dirty frame(s) "
            f"(human={dirty_humans}, text/graphic={dirty_text}, cross-clip replay={cross_clip_dups}) -> "
            f"kept {len(cleaned_segments)} verified-clean unique sub-clip(s) totaling {clean_total_sec:.1f}s "
            f"(min required: {self.min_verified_clean_sec:.0f}s).",
        )
        return cleaned_segments

    async def audit_rendered_shots(
        self,
        *,
        species: dict[str, Any],
        shot_paths: Sequence[Path],
        shot_durations: Sequence[float],
        job_dir: Path,
        audit_label: str = "shot_gate",
        out_shot_phashes: Optional[dict[int, list[imagehash.ImageHash]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> dict[int, tuple[bool, str]]:
        """Final pre-burn-in audit: inspect 3 frames (start, middle, end) + compute phashes for EVERY rendered shot."""
        if not shot_paths:
            return {}

        safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in audit_label) or "shot_gate"
        audit_dir = job_dir / f"shot_audit_{safe_label}"
        audit_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = resolve_binary_or_name("ffmpeg")

        all_frames: list[Path] = []
        shot_frame_ranges: list[tuple[int, list[int]]] = []

        for s_idx, (sp, dur) in enumerate(zip(shot_paths, shot_durations)):
            safe_dur = max(0.8, float(dur))
            probe_times = [
                min(0.25, safe_dur * 0.15),
                safe_dur * 0.50,
                max(safe_dur * 0.85, safe_dur - 0.25),
            ]
            indices: list[int] = []
            for p_i, ts in enumerate(probe_times):
                out_jpg = audit_dir / f"s{s_idx:03d}_p{p_i}.jpg"
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(sp),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=270:480:flags=bilinear",
                    "-q:v",
                    "3",
                    str(out_jpg),
                ]
                await run_tracked_subprocess(cmd, timeout=20.0, cancel_event=cancel_event)
                indices.append(len(all_frames))
                all_frames.append(out_jpg)
            shot_frame_ranges.append((s_idx, indices))

        if out_shot_phashes is not None:
            def _compute_all_shot_phashes() -> dict[int, list[imagehash.ImageHash]]:
                computed: dict[int, list[imagehash.ImageHash]] = {}
                for s_idx, idxs in shot_frame_ranges:
                    hashes: list[imagehash.ImageHash] = []
                    for f_i in idxs:
                        fp = all_frames[f_i]
                        if fp.exists():
                            h = compute_image_phash(fp)
                            if h is not None:
                                hashes.append(h)
                    computed[s_idx] = hashes
                return computed

            out_shot_phashes.update(await asyncio.to_thread(_compute_all_shot_phashes))

        self.db.add_log(
            "INFO",
            "VISION",
            f"Final shot gate [{safe_label}]: auditing {len(all_frames)} frames (3 per shot x {len(shot_paths)} shots) "
            f"for zero humans, zero source text/graphics & perceptual uniqueness...",
        )

        verdicts = await self.audit_frames_zero_tolerance(
            species=species,
            frame_paths=all_frames,
            work_dir=audit_dir,
            audit_label=safe_label,
            batch_size=16,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
            cost_tracker=cost_tracker,
        )
        safe_cleanup(audit_dir)

        shot_status: dict[int, tuple[bool, str]] = {}
        for s_idx, idxs in shot_frame_ranges:
            bad = [verdicts[i] for i in idxs if not verdicts[i].clean]
            if bad:
                reasons = list(dict.fromkeys(b.reason for b in bad if b.reason))
                shot_status[s_idx] = (False, "; ".join(reasons) or "dirty_frame")
            else:
                shot_status[s_idx] = (True, "")
        return shot_status
