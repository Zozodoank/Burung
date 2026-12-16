"""9:16 contact-sheet builder, Vision Pool evaluator, and complementary candidate accumulator."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import imagehash
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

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


def format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _load_badge_font(size: int = 20) -> ImageFont.ImageFont:
    """Load a crisp monospace/sans font on Ubuntu/Linux with safe scalable fallback."""
    return load_pil_font(size=size, style="mono_bold")


def build_contact_sheet_9x16(
    frames: Sequence[tuple[float, Path]],
    output_path: Path,
    tile_size: tuple[int, int] = (270, 480),
) -> tuple[Path, list[imagehash.ImageHash]]:
    """Center-crop 16 frames to 9:16, draw [MM:SS] timestamps, compose 4x4 grid, and compute phashes."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tile_w, tile_h = tile_size
    cols, rows = 4, 4
    sheet = Image.new("RGB", (tile_w * cols, tile_h * rows), color=(6, 8, 13))
    font = _load_badge_font(size=20)
    hashes: list[imagehash.ImageHash] = []

    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for idx in range(cols * rows):
        col = idx % cols
        row = idx // cols
        x0 = col * tile_w
        y0 = row * tile_h

        if idx < len(frames) and frames[idx][1].exists():
            ts_sec, frame_path = frames[idx]
            try:
                with Image.open(frame_path) as img:
                    rgb = img.convert("RGB")
                    w, h = rgb.size
                    crop_w = int(h * 9 / 16)
                    if crop_w <= w and crop_w > 0:
                        left = max(0, (w - crop_w) // 2)
                        cropped = rgb.crop((left, 0, left + crop_w, h))
                    else:
                        crop_h = min(h, int(w * 16 / 9))
                        top = max(0, (h - crop_h) // 2)
                        cropped = rgb.crop((0, top, w, top + crop_h))

                    hashes.append(imagehash.phash(cropped))
                    tile = cropped.resize((tile_w, tile_h), resampling)
            except Exception:
                tile = Image.new("RGB", (tile_w, tile_h), color=(13, 18, 31))
                ts_sec = frames[idx][0]

            draw = ImageDraw.Draw(tile)
            label = f"[{format_mmss(ts_sec)}]"
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            pad_x, pad_y = 8, 5
            draw.rectangle(
                [(6, 6), (6 + text_w + pad_x * 2, 6 + text_h + pad_y * 2)],
                fill=(6, 8, 13),
                outline=(0, 245, 212),
                width=2,
            )
            draw.text((6 + pad_x, 6 + pad_y - 1), label, fill=(241, 245, 249), font=font)
            # Subtle tile divider border
            draw.rectangle([(0, 0), (tile_w - 1, tile_h - 1)], outline=(24, 38, 56), width=1)
            sheet.paste(tile, (x0, y0))
        else:
            blank = Image.new("RGB", (tile_w, tile_h), color=(10, 14, 24))
            draw = ImageDraw.Draw(blank)
            draw.rectangle([(0, 0), (tile_w - 1, tile_h - 1)], outline=(30, 41, 59), width=1)
            sheet.paste(blank, (x0, y0))

    sheet.save(output_path, format="JPEG", quality=88, optimize=True)
    return output_path, hashes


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
    def min_clean_percent(self) -> float:
        return float(self.quota_guard.settings.get("min_clean_percent", 50))

    @property
    def min_continuous_clip_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_continuous_clip_sec", 3.5))

    @property
    def target_clean_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("target_clean_duration_sec", 75))

    @property
    def min_candidate_contribution_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_candidate_contribution_sec", 15.0))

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
        return (
            f"You are an ultra-strict BBC Earth 9:16 vertical wildlife footage quality inspector.\n"
            f"Target wild species: {species['common_name']} ({species['scientific_name']}, category: {species['category']}).\n"
            f"Source video title: {video_title}\n"
            f"Total video duration: {video_duration:.1f} seconds.\n"
            f"This 4x4 contact sheet shows 16 center-cropped 9:16 vertical panels taken evenly across the video "
            f"at timestamps: {ts_summary}.\n\n"
            f"STRICT REJECTION CRITERIA (reject any panel containing):\n"
            f"1. Metal cages, wire mesh, aviary netting, building walls, concrete enclosures, zoos, or artificial captivity.\n"
            f"2. Human hands, trainers/handlers, human faces/people, or blurred censor boxes.\n"
            f"3. Split-screens, decorative frames/borders, permanent hardcoded text/subtitles, or large watermarks/logos inside the 9:16 center area.\n"
            f"4. The target bird severely cut off outside the 9:16 center crop, wrong species, empty frames, heavy motion blur, or severe compression.\n\n"
            f"OUTPUT RULES (STRICT JSON ONLY):\n"
            f"- clean_percentage: number 0..100 representing percentage of panels that are genuinely clean wild 9:16 footage of {species['common_name']}.\n"
            f"- reject_reasons: array of short strings explaining any rejected panels (empty list if 100% clean).\n"
            f"- usable_clips: array of continuous clean timestamp spans where each clip MUST satisfy:\n"
            f"    * end_sec - start_sec >= {self.min_continuous_clip_sec:.1f} seconds (NEVER 1-2s fragments)\n"
            f"    * 0 <= start_sec < end_sec <= {video_duration:.1f}\n"
            f"    * action_tag MUST be one of: {tags_str}\n"
            f"    * visual_quality_score: number 1.0..10.0\n"
            f"Estimate continuous clean spans cleanly around consecutive clean tiles without including dirty tiles.\n"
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

        # Rule 1: Direct pass on Candidate #1 if clean >= 50% AND usable >= 75s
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

        # Rule 2: Complementary accumulation of candidates contributing >= 15s valid clean clips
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
                summary_reason="No candidate contributed >= 15s of valid clean 9:16 footage.",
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
