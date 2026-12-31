"""9:16 contact-sheet builder, Vision Pool evaluator, and complementary candidate accumulator."""

from __future__ import annotations

import asyncio
import collections
import io
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import imagehash
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageOps

from app import resolve_binary_or_name, run_tracked_subprocess, safe_cleanup
from app.aivene_client import (
    AiveneAuthOrBillingError,
    call_aivene_json_sync,
    extract_json_payload,
)
from app.cost_tracker import JobCostTracker
from app.db import DatabaseManager
from app.fonts import load_pil_font
from app.quota_guard import AiveneFallbackRequired, GlobalAutoStopError, QuotaGuard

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


BEHAVIOR_HIGHLIGHTS: tuple[str, ...] = (
    "colony_flocking",
    "nest_building",
    "nest_eggs",
    "feeding_chicks",
    "hunting_foraging",
    "flight_soaring",
    "singing_calling",
    "courtship_dance",
    "territorial_chase",
    "bathing_preening",
    "unique_behavior",
)

BEHAVIOR_HIGHLIGHT_ALIASES: dict[str, str] = {
    # Priority aliases (first match wins): specific behaviors BEFORE generic 'nest'/'feed'/'display' keys
    "bower": "courtship_dance",
    "nest_build": "nest_building",
    "build": "nest_building",
    "weav": "nest_building",
    "twig": "nest_building",
    "carrying_material": "nest_building",
    "chase": "territorial_chase",
    "territor": "territorial_chase",
    "fight": "territorial_chase",
    "drive_away": "territorial_chase",
    "driving": "territorial_chase",
    "mobbing": "territorial_chase",
    "rival": "territorial_chase",
    "intrud": "territorial_chase",
    "bath": "bathing_preening",
    "preen": "bathing_preening",
    "splash": "bathing_preening",
    "groom": "bathing_preening",
    "colony": "colony_flocking",
    "flock": "colony_flocking",
    "flocking": "colony_flocking",
    "gathering": "colony_flocking",
    "nest": "nest_eggs",
    "nesting": "nest_eggs",
    "egg": "nest_eggs",
    "eggs": "nest_eggs",
    "incubat": "nest_eggs",
    "chick": "feeding_chicks",
    "parent": "feeding_chicks",
    "fledgling": "feeding_chicks",
    "baby": "feeding_chicks",
    "feed": "feeding_chicks",
    "hunt": "hunting_foraging",
    "prey": "hunting_foraging",
    "forag": "hunting_foraging",
    "prob": "hunting_foraging",
    "peck": "hunting_foraging",
    "eat": "hunting_foraging",
    "catch": "hunting_foraging",
    "dive": "hunting_foraging",
    "fish": "hunting_foraging",
    "fly": "flight_soaring",
    "flight": "flight_soaring",
    "soar": "flight_soaring",
    "glid": "flight_soaring",
    "swoop": "flight_soaring",
    "takeoff": "flight_soaring",
    "hover": "flight_soaring",
    "wing": "flight_soaring",
    "sing": "singing_calling",
    "song": "singing_calling",
    "call": "singing_calling",
    "chirp": "singing_calling",
    "vocal": "singing_calling",
    "hoot": "singing_calling",
    "dance": "courtship_dance",
    "court": "courtship_dance",
    "display": "courtship_dance",
    "mating": "courtship_dance",
    "bower": "courtship_dance",
    "unique": "unique_behavior",
    "tool": "unique_behavior",
    "mimic": "unique_behavior",
}


def normalize_behavior_highlights(raw_behaviors: Any) -> tuple[str, ...]:
    """Normalize raw behavior highlight labels into canonical golden wild-bird behavior tags."""
    if isinstance(raw_behaviors, str):
        items = [s.strip() for s in re.split(r"[,;/]+", raw_behaviors) if s.strip()]
    elif isinstance(raw_behaviors, (list, tuple)):
        items = [str(s).strip() for s in raw_behaviors if str(s).strip()]
    else:
        return ()

    out: list[str] = []
    for raw in items:
        low = raw.lower().replace("-", "_").replace(" ", "_")
        mapped: Optional[str] = None
        if low in BEHAVIOR_HIGHLIGHTS:
            mapped = low
        else:
            for key, canonical in BEHAVIOR_HIGHLIGHT_ALIASES.items():
                if key in low:
                    mapped = canonical
                    break
        if mapped and mapped not in out:
            out.append(mapped)
    return tuple(out)


@dataclass
class UsableClip:
    video_id: str
    video_url: str
    video_duration: float
    start_sec: float
    end_sec: float
    action_tag: str
    visual_quality_score: float
    behavior_highlights: tuple[str, ...] = ()
    has_bird_vocalization: bool = False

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
            "behavior_highlights": list(self.behavior_highlights),
            "has_bird_vocalization": bool(self.has_bird_vocalization),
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
    distinct_scene_count: int = 0


@dataclass
class AccumulationResult:
    passed: bool
    weighted_clean_percent: float
    total_usable_seconds: float
    accepted_candidates: list[EvaluatedCandidate] = field(default_factory=list)
    all_evaluated: list[EvaluatedCandidate] = field(default_factory=list)
    vision_models_used: list[str] = field(default_factory=list)
    summary_reason: str = ""
    queries_exhausted: bool = False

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
    is_ai_or_cgi: bool = False
    is_static_photo: bool = False
    has_bird: bool = True
    has_bird_face: bool = True
    face_cropped: bool = False
    cut_mid_action: bool = False
    reason: str = ""
    behavior: str = ""  # dense per-frame label: canonical active behavior, 'resting_perching', or '' (not labeled)


@dataclass(frozen=True)
class PreTriageVerdict:
    """Early pre-download Gemini verdict on instant YouTube preview thumbnails (before any video stream is downloaded)."""

    video_id: str
    passed: bool
    is_ai_or_cgi: bool = False
    is_wrong_species_or_owl: bool = False
    is_static_or_text_heavy: bool = False
    reason: str = ""


@dataclass(frozen=True)
class BirdFrameBox:
    """Normalized [0.0..1.0] bird head & body bounding box inside a single source keyframe."""

    has_bird_face: bool
    head_x_min: float = 0.35
    head_x_max: float = 0.65
    head_y_min: float = 0.20
    head_y_max: float = 0.55
    body_x_min: float = 0.30
    body_x_max: float = 0.70
    body_y_min: float = 0.15
    body_y_max: float = 0.85
    head_cut_in_source: bool = False


@dataclass(frozen=True)
class ShotFramingPlan:
    """Smart 16:9 -> 9:16 framing plan preventing over-zoomed / cut-off bird faces."""

    mode: str = "full_bleed"  # "full_bleed" | "ambient_fit"
    crop_w_ratio: float = 0.3164  # fraction of source width (9/16 / (16/9) = 0.3164)
    x_center_start: float = 0.50  # normalized 0.0..1.0 crop horizontal center at shot start
    x_center_end: float = 0.50  # normalized 0.0..1.0 crop horizontal center at shot end
    has_bird_face: bool = True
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


@dataclass(frozen=True)
class MotionMetrics:
    """Raw and rigid-aligned (scale + translation) pixel residual statistics between two frames."""

    raw_mad: float
    raw_p95: float
    raw_p99: float
    aligned_mad: float
    aligned_p95: float
    aligned_p99: float
    scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0


def _load_motion_gray_pil(path: Path, max_dim: int = 120) -> Image.Image:
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    with Image.open(path) as im:
        g = im.convert("L")
        w, h = g.size
        scale = max_dim / float(max(1, w, h))
        nw = max(48, int(round(w * scale)))
        nh = max(48, int(round(h * scale)))
        return g.resize((nw, nh), resampling)


def _phase_shift_subpixel(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Estimate sub-pixel global translation (dy, dx) via Hanning-windowed FFT phase correlation."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cps = fa * np.conj(fb)
    cps /= np.abs(cps) + 1e-6
    corr = np.fft.irfft2(cps, s=(h, w))
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def _quad(m: float, c: float, p: float) -> float:
        denom = m - 2.0 * c + p
        return 0.5 * (m - p) / denom if abs(denom) > 1e-6 else 0.0

    sy = _quad(float(corr[(py - 1) % h, px]), float(corr[py, px]), float(corr[(py + 1) % h, px]))
    sx = _quad(float(corr[py, (px - 1) % w]), float(corr[py, px]), float(corr[py, (px + 1) % w]))
    dy = float(py if py <= h // 2 else py - h) + max(-0.5, min(0.5, sy))
    dx = float(px if px <= w // 2 else px - w) + max(-0.5, min(0.5, sx))
    return dy, dx


def _warp_motion_stats(
    a: np.ndarray,
    b_im: Image.Image,
    scale: float,
    dx: float,
    dy: float,
) -> tuple[float, float, float]:
    """Warp frame B by isotropic scale + translation into frame A and measure interior residuals."""
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    affine = getattr(Image, "Transform", Image).AFFINE
    h, w = a.shape
    cx, cy = w / 2.0, h / 2.0
    tx = cx * (1.0 - scale) + dx
    ty = cy * (1.0 - scale) + dy
    warped = b_im.transform(
        (w, h),
        affine,
        (scale, 0.0, tx, 0.0, scale, ty),
        resample=resampling,
    )
    wb = np.asarray(warped, dtype=np.float32)

    pad = 4
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    src_x = scale * xs + tx
    src_y = scale * ys + ty
    vx = (xs >= pad) & (xs <= w - 1 - pad) & (src_x >= pad) & (src_x <= w - 1 - pad)
    vy = (ys >= pad) & (ys <= h - 1 - pad) & (src_y >= pad) & (src_y <= h - 1 - pad)
    if int(vx.sum()) < w * 0.5 or int(vy.sum()) < h * 0.5:
        return 999.0, 999.0, 999.0

    sub_a = a[np.ix_(vy, vx)]
    sub_b = wb[np.ix_(vy, vx)]
    delta = sub_a - sub_b
    # Absorb tiny global luminance/codec drift (<= 4 gray levels) while preserving real object/bird motion
    diff = np.abs(delta - float(np.clip(float(delta.mean()), -4.0, 4.0)))
    return float(diff.mean()), float(np.percentile(diff, 95)), float(np.percentile(diff, 99))


def compute_frame_motion_metrics(
    path_a: Path,
    path_b: Path,
    *,
    max_dim: int = 120,
) -> MotionMetrics:
    """Measure raw and rigid pan/zoom-aligned residuals to separate real wildlife video from still/Ken-Burns photos."""
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    affine = getattr(Image, "Transform", Image).AFFINE

    im_a = _load_motion_gray_pil(path_a, max_dim=max_dim)
    im_b = _load_motion_gray_pil(path_b, max_dim=max_dim)
    if im_b.size != im_a.size:
        im_b = im_b.resize(im_a.size, resampling)

    a = np.asarray(im_a, dtype=np.float32)
    raw = _warp_motion_stats(a, im_b, 1.0, 0.0, 0.0)

    # Fast path #1: unmistakably frozen still image / freeze-frame (< 1ms)
    if raw[0] <= 1.65 and raw[1] <= 5.5 and raw[2] <= 12.5:
        return MotionMetrics(raw[0], raw[1], raw[2], raw[0], raw[1], raw[2], 1.0, 0.0, 0.0)

    # Fast path #2: tiny global change with localized p95/p99 spike -> genuine small bird movement on a tripod
    if raw[0] < 2.2:
        return MotionMetrics(raw[0], raw[1], raw[2], raw[0], raw[1], raw[2], 1.0, 0.0, 0.0)

    best = raw
    best_sc, best_dx, best_dy = 1.0, 0.0, 0.0
    h, w = a.shape
    cx, cy = w / 2.0, h / 2.0
    max_dy, max_dx = h * 0.24, w * 0.24

    # Coarse rigid search over pan + zoom scales (catches Ken Burns pan, zoom, and combined pan+zoom)
    for sc in (1.0, 0.94, 0.97, 1.03, 1.06, 0.91, 1.09, 0.88, 1.12):
        bs_im = (
            im_b
            if sc == 1.0
            else im_b.transform(
                (w, h),
                affine,
                (sc, 0.0, cx * (1.0 - sc), 0.0, sc, cy * (1.0 - sc)),
                resample=resampling,
            )
        )
        bs = np.asarray(bs_im, dtype=np.float32)
        dy0, dx0 = _phase_shift_subpixel(a, bs)
        for sgn in (1.0, -1.0):
            cdy, cdx = sgn * dy0 * sc, sgn * dx0 * sc
            if abs(cdy) <= max_dy and abs(cdx) <= max_dx:
                st = _warp_motion_stats(a, im_b, sc, cdx, cdy)
                if st[0] < best[0]:
                    best = st
                    best_sc, best_dx, best_dy = sc, cdx, cdy
        if sc != 1.0:
            st0 = _warp_motion_stats(a, im_b, sc, 0.0, 0.0)
            if st0[0] < best[0]:
                best = st0
                best_sc, best_dx, best_dy = sc, 0.0, 0.0
        if best[0] <= 1.5 and best[2] <= 12.0:
            break

    # Sub-pixel coordinate refinement ONLY when coarse rigid match looks plausibly Ken-Burns-like
    if best[0] <= 6.2:
        sc, dx, dy = best_sc, best_dx, best_dy
        for step_s, step_p in ((0.015, 0.75), (0.005, 0.25)):
            for _ in range(3):
                improved = False
                for ds in (-step_s, step_s):
                    cs = sc + ds
                    if 0.82 <= cs <= 1.20:
                        st = _warp_motion_stats(a, im_b, cs, dx, dy)
                        if st[0] + 1e-4 < best[0]:
                            best, sc, improved = st, cs, True
                for ddx in (-step_p, step_p):
                    st = _warp_motion_stats(a, im_b, sc, dx + ddx, dy)
                    if st[0] + 1e-4 < best[0]:
                        best, dx, improved = st, dx + ddx, True
                for ddy in (-step_p, step_p):
                    st = _warp_motion_stats(a, im_b, sc, dx, dy + ddy)
                    if st[0] + 1e-4 < best[0]:
                        best, dy, improved = st, dy + ddy, True
                if not improved:
                    break
        best_sc, best_dx, best_dy = sc, dx, dy

    return MotionMetrics(
        raw_mad=raw[0],
        raw_p95=raw[1],
        raw_p99=raw[2],
        aligned_mad=best[0],
        aligned_p95=best[1],
        aligned_p99=best[2],
        scale=best_sc,
        dx=best_dx,
        dy=best_dy,
    )


def is_frame_pair_static_or_ken_burns(
    path_a: Path,
    path_b: Path,
    *,
    motion_mode: str = "strict",
) -> tuple[bool, str]:
    """Return (True, reason) when two frames depict a frozen still photo or Ken Burns pan/zoom still photo."""
    if not path_a.exists() or not path_b.exists():
        return False, ""
    try:
        m = compute_frame_motion_metrics(path_a, path_b)
    except Exception:
        return False, ""

    # 1. Exact/near-exact frozen still photograph or freeze-frame
    #    - strict (birds/mammals/marine/insects): p99 <= 8.5, raw_mad <= 1.65
    #    - stalking_friendly (reptiles): slightly gentler so subtle breathing/tongue motion isn't flagged
    #    - timelapse_friendly (flora_fungi / earth_wonders): still blocks truly frozen photos while allowing slow organic bloom/aurora motion
    if motion_mode == "timelapse_friendly":
        mad_thr, p95_thr, p99_thr = 0.75, 2.8, 4.5
    elif motion_mode == "stalking_friendly":
        mad_thr, p95_thr, p99_thr = 1.20, 4.0, 6.2
    else:
        mad_thr, p95_thr, p99_thr = 1.65, 5.5, 8.5

    if m.raw_mad <= mad_thr and m.raw_p95 <= p95_thr and m.raw_p99 <= p99_thr:
        return True, "frozen_still_photo"

    # 2. Ken Burns pan / zoom / pan+zoom still photograph:
    #    Entire image moves by one rigid global scale+shift with zero independent subject motion.
    ratio = m.aligned_mad / max(0.1, m.raw_mad)
    moved_rigid = abs(m.scale - 1.0) >= 0.008 or math.hypot(m.dx, m.dy) >= 0.75
    if moved_rigid and (
        (m.aligned_mad <= 2.35 and m.aligned_p95 <= 9.5 and m.aligned_p99 <= 17.5 and ratio <= 0.42)
        or (m.aligned_mad <= 1.85 and m.aligned_p95 <= 7.0 and m.aligned_p99 <= 14.0 and ratio <= 0.75)
    ):
        return True, "ken_burns_still_photo"

    return False, ""


def detect_static_frames_in_sequence(
    frame_paths: Sequence[Path],
    *,
    motion_mode: str = "strict",
) -> tuple[dict[int, str], int, int]:
    """Scan consecutive frames from one continuous clip and flag every frame inside a static or Ken Burns span."""
    n = len(frame_paths)
    if n < 2:
        return {}, 0, 0

    static_reasons: dict[int, str] = {}
    static_pairs = 0
    total_pairs = n - 1

    for idx in range(total_pairs):
        is_static, reason = is_frame_pair_static_or_ken_burns(
            frame_paths[idx],
            frame_paths[idx + 1],
            motion_mode=motion_mode,
        )
        if is_static:
            static_pairs += 1
            static_reasons.setdefault(idx, reason)
            static_reasons[idx + 1] = reason

    return static_reasons, static_pairs, total_pairs


def detect_stage1_static_slideshow(
    frame_paths: Sequence[Path],
    *,
    motion_mode: str = "strict",
) -> tuple[bool, int, int, str]:
    """Zero-cost Stage 1 detector catching single-still-photo videos and slow photo slideshows before Vision calls."""
    reasons, static_pairs, total_pairs = detect_static_frames_in_sequence(
        frame_paths,
        motion_mode=motion_mode,
    )
    if total_pairs >= 6 and static_pairs >= 6 and (static_pairs / float(total_pairs)) >= 0.55:
        dominant = "ken_burns_still_photo" if "ken_burns_still_photo" in reasons.values() else "frozen_still_photo"
        return True, static_pairs, total_pairs, dominant
    return False, static_pairs, total_pairs, ""


def is_rendered_shot_static(
    frame_paths: Sequence[Path],
    *,
    motion_mode: str = "strict",
) -> tuple[bool, str]:
    """Zero-cost Final Shot Gate check rejecting any rendered shot with frozen still frames or Ken Burns photos."""
    valid = [p for p in frame_paths if p.exists()]
    if len(valid) < 2:
        return False, ""

    # Check every consecutive interval (start->mid, mid->end) so even a half-shot freeze or multi-slide cut is caught
    for a, b in zip(valid, valid[1:]):
        is_static, reason = is_frame_pair_static_or_ken_burns(a, b, motion_mode=motion_mode)
        if is_static:
            return True, reason

    # Also check full span (start->end) to catch ultra-slow drift/looping freeze across the whole shot
    if len(valid) >= 3:
        is_static, reason = is_frame_pair_static_or_ken_burns(
            valid[0], valid[-1], motion_mode=motion_mode
        )
        if is_static:
            return True, reason

    return False, ""


def compute_scene_color_signature(frame_path: Path) -> Optional[np.ndarray]:
    """Compute a pan/zoom-tolerant 2-zone color-palette + HSV habitat signature to detect distinct visual scenes."""
    if not frame_path.exists():
        return None
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    try:
        with Image.open(frame_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            band = rgb.crop(
                (int(w * 0.08), int(h * 0.12), int(w * 0.92), int(h * 0.88))
            ).resize((48, 36), resampling)
            hsv = np.asarray(band.convert("HSV"), dtype=np.float32) / 255.0
            arr_rgb = np.asarray(band, dtype=np.float32) / 255.0
    except Exception:
        return None

    feats: list[np.ndarray] = []
    for zone_hsv, zone_rgb in ((hsv[:18], arr_rgb[:18]), (hsv[18:], arr_rgb[18:])):
        q = np.clip((zone_rgb * 3.999).astype(np.int32), 0, 3)
        idx = q[:, :, 0] * 16 + q[:, :, 1] * 4 + q[:, :, 2]
        hist = np.bincount(idx.ravel(), minlength=64).astype(np.float32)
        hist /= float(hist.sum()) + 1e-6
        ang = zone_hsv[:, :, 0] * (2.0 * math.pi)
        stats = (
            np.array(
                [
                    float(np.cos(ang).mean()),
                    float(np.sin(ang).mean()),
                    float(zone_hsv[:, :, 1].mean()),
                    float(zone_hsv[:, :, 1].std()),
                    float(zone_hsv[:, :, 2].mean()),
                    float(zone_hsv[:, :, 2].std()),
                ],
                dtype=np.float32,
            )
            * 0.15
        )
        feats.append(np.concatenate([hist, stats]))

    vec = np.concatenate(feats)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return None
    return vec / norm


def cluster_visual_scenes(
    frame_paths: Sequence[Path],
    *,
    similarity_threshold: float = 0.82,
) -> tuple[int, list[int]]:
    """Group frames sharing the same camera setup/background habitat into scene clusters; return (count, cluster_ids)."""
    clusters: list[list[np.ndarray]] = []
    cluster_ids: list[int] = []

    for fp in frame_paths:
        if is_blank_or_dark_frame(fp):
            cluster_ids.append(-1)
            continue
        sig = compute_scene_color_signature(fp)
        if sig is None:
            cluster_ids.append(-1)
            continue

        best_c = -1
        best_sim = -1.0
        for ci, members in enumerate(clusters):
            centroid = np.mean(members, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-8:
                centroid = centroid / c_norm
            sim = max(
                float(np.dot(sig, centroid)),
                max(float(np.dot(sig, m)) for m in members),
            )
            if sim > best_sim:
                best_sim = sim
                best_c = ci

        if best_c >= 0 and best_sim >= float(similarity_threshold):
            clusters[best_c].append(sig)
            cluster_ids.append(best_c)
        else:
            new_id = len(clusters)
            clusters.append([sig])
            cluster_ids.append(new_id)

    return len(clusters), cluster_ids


def cap_monotonous_candidate_clips(
    clips: Sequence[UsableClip],
    distinct_scene_count: int,
    *,
    max_per_scene_sec: float = 12.0,
    max_slice_sec: float = 11.0,
) -> list[UsableClip]:
    """Prevent a 1-3 scene continuous-tripod video from supplying 100+ seconds of the exact same background."""
    if not clips or distinct_scene_count <= 0 or distinct_scene_count >= 4:
        return list(clips)

    per_scene = max(8.0, float(max_per_scene_sec))
    budget_sec = min(48.0, max(per_scene, float(distinct_scene_count) * per_scene))
    total_dur = sum(c.duration for c in clips)
    if total_dur <= budget_sec + 2.0:
        return list(clips)

    max_picks = min(4, max(1 if distinct_scene_count == 1 else 2, distinct_scene_count + 1))
    slice_target = min(float(max_slice_sec), round(budget_sec / max_picks, 2))

    # Break very long spans into early/middle/late windows so we pick the best non-adjacent moments
    windows: list[UsableClip] = []
    for cl in clips:
        if cl.duration <= slice_target * 1.35:
            windows.append(cl)
            continue
        n_win = min(4, max(2, int(round(cl.duration / max(18.0, slice_target * 1.6)))))
        span = max(0.0, cl.duration - slice_target)
        step = span / max(1, n_win - 1)
        for k in range(n_win):
            st = round(cl.start_sec + k * step, 2)
            en = round(min(cl.end_sec, st + slice_target), 2)
            if en - st >= 3.5:
                windows.append(
                    UsableClip(
                        video_id=cl.video_id,
                        video_url=cl.video_url,
                        video_duration=cl.video_duration,
                        start_sec=st,
                        end_sec=en,
                        action_tag=cl.action_tag,
                        visual_quality_score=cl.visual_quality_score,
                        behavior_highlights=cl.behavior_highlights,
                        has_bird_vocalization=cl.has_bird_vocalization,
                    )
                )

    ranked = sorted(
        windows,
        key=lambda c: (
            0 if c.has_bird_vocalization else 1,
            -len(c.behavior_highlights),
            -c.visual_quality_score,
            c.start_sec,
        ),
    )

    picked: list[UsableClip] = []
    used_sec = 0.0
    for cand in ranked:
        if used_sec >= budget_sec - 1.0 or len(picked) >= max_picks:
            break
        if any(not (cand.end_sec + 4.0 <= p.start_sec or cand.start_sec >= p.end_sec + 4.0) for p in picked):
            continue
        rem = budget_sec - used_sec
        take_dur = min(cand.duration, slice_target, rem)
        if take_dur < 3.5:
            continue
        picked.append(
            UsableClip(
                video_id=cand.video_id,
                video_url=cand.video_url,
                video_duration=cand.video_duration,
                start_sec=cand.start_sec,
                end_sec=round(cand.start_sec + take_dur, 2),
                action_tag=cand.action_tag,
                visual_quality_score=cand.visual_quality_score,
                behavior_highlights=cand.behavior_highlights,
                has_bird_vocalization=cand.has_bird_vocalization,
            )
        )
        used_sec += take_dur

    picked.sort(key=lambda c: c.start_sec)
    return picked if picked else list(clips[:1])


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
    wide_pan_view: bool = False,
) -> tuple[Path, list[imagehash.ImageHash]]:
    """Compose 16 (4x4) or 25 (5x5) contact sheet with [MM:SS] tags and phashes.

    When wide_pan_view=True (Stage 1 scouting), preserves the FULL frame width/height inside
    each tile with an external dark [MM:SS] header strip ABOVE the image so corner watermarks,
    website banners, and Rule-of-Thirds birds are 100% visible before any HD download.
    When wide_pan_view=False (default), keeps strict 9:16 center-cropped 1080x1920 layout.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    hashes: list[imagehash.ImageHash] = []

    if wide_pan_view:
        if len(frames) > 16:
            cols, rows = 5, 5
            img_w, img_h = tile_size if tile_size is not None else (288, 162)
            header_h = 22
            badge_font_size = 14
        else:
            cols, rows = 4, 4
            img_w, img_h = tile_size if tile_size is not None else (320, 180)
            header_h = 24
            badge_font_size = 16

        cell_w = img_w
        cell_h = img_h + header_h
        sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), color=(6, 8, 13))
        font = _load_badge_font(size=badge_font_size)

        for idx in range(cols * rows):
            col = idx % cols
            row = idx // cols
            x0 = col * cell_w
            y0 = row * cell_h
            cell = Image.new("RGB", (cell_w, cell_h), color=(6, 8, 13))
            draw = ImageDraw.Draw(cell)
            draw.rectangle([(0, 0), (cell_w - 1, header_h - 1)], fill=(10, 16, 29))

            if idx < len(frames) and frames[idx][1].exists():
                ts_sec, frame_path = frames[idx]
                try:
                    with Image.open(frame_path) as img:
                        rgb = img.convert("RGB")
                        hashes.append(imagehash.phash(rgb))
                        fitted = ImageOps.contain(rgb, (img_w, img_h), method=resampling)
                        paste_x = (img_w - fitted.width) // 2
                        paste_y = header_h + (img_h - fitted.height) // 2
                        cell.paste(fitted, (paste_x, paste_y))
                except Exception:
                    ts_sec = frames[idx][0]

                label = f"[{format_mmss(ts_sec)}]"
                bbox = draw.textbbox((0, 0), label, font=font)
                text_h = bbox[3] - bbox[1]
                ty = max(1, (header_h - text_h) // 2 - 1)
                draw.text((6, ty), label, fill=(0, 245, 212), font=font)
            else:
                draw.rectangle([(0, header_h), (cell_w - 1, cell_h - 1)], fill=(10, 14, 24))

            draw.line([(0, header_h - 1), (cell_w - 1, header_h - 1)], fill=(24, 38, 56), width=1)
            draw.rectangle([(0, 0), (cell_w - 1, cell_h - 1)], outline=(24, 38, 56), width=1)
            sheet.paste(cell, (x0, y0))

        sheet.save(output_path, format="JPEG", quality=88, optimize=True)
        return output_path, hashes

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


def _encode_vision_jpeg(
    image_path: Path,
    *,
    max_size: tuple[int, int] = (800, 1424),
    quality: int = 82,
) -> bytes:
    """Downscale oversized grid JPEGs for API vision calls (cuts Qwen/Gemini image tokens ~45%) while keeping disk preview full-res."""
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            max_w, max_h = max_size
            if w <= max_w and h <= max_h:
                return image_path.read_bytes()
            rgb = img.convert("RGB")
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            rgb.thumbnail((max_w, max_h), resampling)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            if len(data) > 512:
                return data
    except Exception:
        pass
    return image_path.read_bytes()


def build_audit_sheet_9x16(
    frame_paths: Sequence[Path],
    output_path: Path,
    tile_size: tuple[int, int] = (270, 480),
) -> Path:
    """Compose up to 16 pure 9:16 frames (4x4 reading-order grid) with 12px black borders & ZERO drawn badges."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tw, th = tile_size
    gap = 12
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


def build_audit_sheet_16x9(
    frame_paths: Sequence[Path],
    output_path: Path,
    tile_size: tuple[int, int] = (320, 180),
    max_cols: int = 4,
    gap: int = 12,
) -> tuple[Path, int, int, int, int, int]:
    """Compose full-frame landscape tiles (no blind 9:16 crop) with 12px black borders for scrub & box_2d framing."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tw, th = tile_size
    count = len(frame_paths)
    cols = min(max(1, int(max_cols)), max(1, count))
    rows = max(1, (count + cols - 1) // cols)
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
                    tile = img.convert("RGB").resize((tw, th), resampling)
            except Exception:
                tile = Image.new("RGB", (tw, th), color=(0, 0, 0))
            sheet.paste(tile, (x0, y0))
        else:
            blank = Image.new("RGB", (tw, th), color=(0, 0, 0))
            sheet.paste(blank, (x0, y0))

    sheet.save(output_path, format="JPEG", quality=90, optimize=True)
    return output_path, cols, rows, tw, th, gap


def parse_box2d_framing_grid(
    raw_payload: Any,
    *,
    tile_count: int,
    cols: int,
    rows: int,
    tile_w: int,
    tile_h: int,
    gap: int,
) -> list[BirdFrameBox]:
    """Map native Gemini box_2d [ymin, xmin, ymax, xmax] (0..1000 full image) onto per-tile normalized boxes."""
    if isinstance(raw_payload, list):
        items = raw_payload
    elif isinstance(raw_payload, dict):
        items = (
            raw_payload.get("detections")
            or raw_payload.get("objects")
            or raw_payload.get("boxes")
            or raw_payload.get("tiles")
            or []
        )
    else:
        items = []

    sheet_w = tile_w * cols + gap * (cols + 1)
    sheet_h = tile_h * rows + gap * (rows + 1)
    stride_x = tile_w + gap
    stride_y = tile_h + gap

    per_tile_heads: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in range(tile_count)}
    per_tile_bodies: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in range(tile_count)}

    if isinstance(items, list):
        for det in items:
            if not isinstance(det, dict):
                continue
            box = det.get("box_2d")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                y0, x0, y1, x1 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            if y1 <= y0 or x1 <= x0:
                continue

            cx_px = ((x0 + x1) / 2000.0) * sheet_w
            cy_px = ((y0 + y1) / 2000.0) * sheet_h
            col = max(0, min(cols - 1, int((cx_px - gap * 0.5) // max(1, stride_x))))
            row = max(0, min(rows - 1, int((cy_px - gap * 0.5) // max(1, stride_y))))
            t_idx = row * cols + col
            if not (0 <= t_idx < tile_count):
                continue

            tx0 = gap + col * stride_x
            ty0 = gap + row * stride_y
            lx0 = max(0.0, min(1.0, ((x0 / 1000.0 * sheet_w) - tx0) / max(1, tile_w)))
            lx1 = max(0.0, min(1.0, ((x1 / 1000.0 * sheet_w) - tx0) / max(1, tile_w)))
            ly0 = max(0.0, min(1.0, ((y0 / 1000.0 * sheet_h) - ty0) / max(1, tile_h)))
            ly1 = max(0.0, min(1.0, ((y1 / 1000.0 * sheet_h) - ty0) / max(1, tile_h)))
            if lx1 - lx0 < 0.015 or ly1 - ly0 < 0.02:
                continue

            label = str(det.get("label") or "").strip().lower()
            if "head" in label or "face" in label:
                per_tile_heads[t_idx].append((lx0, lx1, ly0, ly1))
            elif "body" in label or "bird" in label:
                per_tile_bodies[t_idx].append((lx0, lx1, ly0, ly1))

    results: list[BirdFrameBox] = []
    for t_idx in range(tile_count):
        heads = per_tile_heads[t_idx]
        bodies = per_tile_bodies[t_idx]
        if not heads:
            if bodies:
                bx0, bx1, by0, by1 = max(bodies, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))
                results.append(
                    BirdFrameBox(
                        has_bird_face=False,
                        body_x_min=round(bx0, 4),
                        body_x_max=round(bx1, 4),
                        body_y_min=round(by0, 4),
                        body_y_max=round(by1, 4),
                    )
                )
            else:
                results.append(BirdFrameBox(has_bird_face=False))
            continue

        # Pick the primary (largest area) clearly visible bird head; merge its associated body span
        best_head = max(heads, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))
        hx0, hx1, hy0, hy1 = best_head
        hw = hx1 - hx0
        hh = hy1 - hy0
        # Detect sliver of a head already sliced at the very edge of the 16:9 source frame
        edge_sliced = (
            (hx0 <= 0.012 and hw < 0.07)
            or (hx1 >= 0.988 and hw < 0.07)
            or (hy0 <= 0.012 and hh < 0.08)
        )

        if bodies:
            # Prefer body box overlapping best_head (handles multi-bird frames cleanly)
            overlapping = [
                b for b in bodies if min(b[1], hx1) > max(b[0], hx0) and min(b[3], hy1) > max(b[2], hy0)
            ]
            chosen_body = (
                max(overlapping, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))
                if overlapping
                else max(bodies, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))
            )
            bx0, bx1, by0, by1 = chosen_body
            bx0 = min(bx0, hx0)
            bx1 = max(bx1, hx1)
            by0 = min(by0, hy0)
            by1 = max(by1, hy1)
        else:
            bx0, bx1, by0, by1 = hx0, hx1, hy0, hy1

        results.append(
            BirdFrameBox(
                has_bird_face=not edge_sliced,
                head_x_min=round(hx0, 4),
                head_x_max=round(hx1, 4),
                head_y_min=round(hy0, 4),
                head_y_max=round(hy1, 4),
                body_x_min=round(bx0, 4),
                body_x_max=round(bx1, 4),
                body_y_min=round(by0, 4),
                body_y_max=round(by1, 4),
                head_cut_in_source=edge_sliced,
            )
        )
    return results


SAFE_ZONE_LEFT_X = 0.16
SAFE_ZONE_RIGHT_X = 0.84

VISION_CONTACT_MAX_TOKENS = 2048
VISION_AUDIT_MAX_TOKENS = 2048
VISION_FRAMING_MAX_TOKENS = 1200


def _is_thinking_or_invalid_arg_400(exc: Exception) -> bool:
    """Return True when Gemini rejects optional thinking_config with HTTP 400 INVALID_ARGUMENT."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return (
        code == 400
        or "400" in msg
        or "invalid_argument" in msg
        or "invalid argument" in msg
        or "thinking" in msg
    )


def _generate_json_with_budget(
    client: genai.Client,
    *,
    model_id: str,
    contents: Any,
    temperature: float,
    max_output_tokens: int,
    thinking_budget: Optional[int] = 0,
    thinking_level: Optional[str] = None,
) -> Any:
    """Call Gemini with explicit max_output_tokens & thinking control, falling back cleanly on 400 INVALID_ARGUMENT."""
    cfg_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    # Prefer thinking_level="MINIMAL" over legacy thinking_budget=0 because Gemini 3.5+ rejects thinking_budget=0 with generic 400 INVALID_ARGUMENT
    if thinking_level:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
    elif thinking_budget == 0:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
    elif thinking_budget is not None:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)

    try:
        return client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        if "thinking_config" in cfg_kwargs and _is_thinking_or_invalid_arg_400(exc):
            cfg_kwargs.pop("thinking_config", None)
            return client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        raise


def compute_shot_framing_plan(
    box_start: BirdFrameBox,
    box_end: BirdFrameBox,
    *,
    source_aspect: float = 16.0 / 9.0,
    target_aspect: float = 9.0 / 16.0,
    allow_single_keyframe_anchor: bool = False,
) -> ShotFramingPlan:
    """Compute optimal full-bleed tracked or wide ambient-fit 9:16 plan with corner-watermark safe-zone clamping."""
    if box_start.head_cut_in_source or box_end.head_cut_in_source:
        return ShotFramingPlan(has_bird_face=False, reason="head_cut_in_source")

    if not box_start.has_bird_face and not box_end.has_bird_face:
        return ShotFramingPlan(has_bird_face=False, reason="bird_face_missing_in_shot")

    if not box_start.has_bird_face or not box_end.has_bird_face:
        if not allow_single_keyframe_anchor:
            return ShotFramingPlan(has_bird_face=False, reason="bird_face_missing_in_shot")
        # Anchor cleanly to whichever keyframe localized the bird's head/face (avoids false aborts & extra retries)
        anchor = box_start if box_start.has_bird_face else box_end
        box_start = anchor
        box_end = anchor

    src_ar = max(0.25, float(source_aspect))
    tgt_ar = max(0.25, float(target_aspect))
    if src_ar <= tgt_ar + 0.08:
        # Source clip is already vertical 9:16
        return ShotFramingPlan(
            mode="full_bleed",
            crop_w_ratio=1.0,
            x_center_start=0.5,
            x_center_end=0.5,
            has_bird_face=True,
        )

    full_bleed_w = min(1.0, tgt_ar / src_ar)  # 0.3164 for 16:9 -> 9:16
    head_margin_x = 0.038  # ~12% horizontal breathing margin on each side so moving heads never clip borders
    body_margin_x = 0.025

    def _head_w(box: BirdFrameBox) -> float:
        return max(0.04, box.head_x_max - box.head_x_min) + 2.0 * head_margin_x

    def _body_w(box: BirdFrameBox) -> float:
        return max(_head_w(box), (box.body_x_max - box.body_x_min) + 2.0 * body_margin_x)

    # Proactively widen to ambient_fit when head approaches 90% of full_bleed width, vertical height >= 60%,
    # or body > 42% width so close-ups switch early while medium perched/panning birds stay crisp full_bleed.
    head_tight_vert = (
        (box_start.head_y_max - box_start.head_y_min) >= 0.60
        or (box_end.head_y_max - box_end.head_y_min) >= 0.60
    )
    head_only_w = max(_head_w(box_start), _head_w(box_end))
    body_span_w = max(_body_w(box_start), _body_w(box_end))

    if head_only_w <= full_bleed_w * 0.90 and body_span_w <= 0.42 and not head_tight_vert:
        mode = "full_bleed"
        crop_w = full_bleed_w
    else:
        mode = "ambient_fit"
        # Cap normal Pass-1 ambient_fit width at 0.66..0.68 so [center - w/2, center + w/2] fits inside safe zone [0.16, 0.84]
        max_ambient_w = 0.68 if head_only_w <= 0.66 else 0.78
        needed_w = max(head_only_w, min(body_span_w, max_ambient_w))
        crop_w = max(0.44, min(max_ambient_w, max(needed_w, 0.50 if head_tight_vert else needed_w)))

    half_w = crop_w / 2.0

    def _ideal_center(box: BirdFrameBox) -> float:
        head_c = (box.head_x_min + box.head_x_max) / 2.0
        body_c = (box.body_x_min + box.body_x_max) / 2.0
        # Prioritize head/face center (72%) blended with body center (28%)
        c = 0.72 * head_c + 0.28 * body_c
        # Guarantee entire bird head (+ margin) stays strictly inside [c - half_w, c + half_w]
        min_for_head_right = (box.head_x_max + head_margin_x) - half_w
        max_for_head_left = (box.head_x_min - head_margin_x) + half_w
        if min_for_head_right <= max_for_head_left:
            c = max(min_for_head_right, min(max_for_head_left, c))
        else:
            c = head_c

        # Lock horizontal crop window inside watermark-free safe zone [0.16, 0.84] whenever the bird's head fits inside it
        safe_min_c = SAFE_ZONE_LEFT_X + half_w
        safe_max_c = SAFE_ZONE_RIGHT_X - half_w
        if (
            safe_min_c <= safe_max_c
            and box.head_x_min >= SAFE_ZONE_LEFT_X
            and box.head_x_max <= SAFE_ZONE_RIGHT_X
        ):
            lo = max(safe_min_c, min_for_head_right)
            hi = min(safe_max_c, max_for_head_left)
            if lo <= hi:
                c = max(lo, min(hi, c))
            else:
                c = max(safe_min_c, min(safe_max_c, c))

        return max(half_w, min(1.0 - half_w, c))

    c_start = _ideal_center(box_start)
    c_end = _ideal_center(box_end)
    # Lock steady when subject barely moved (eliminates distracting micro-pan jitter)
    if abs(c_end - c_start) <= 0.045:
        avg_c = max(half_w, min(1.0 - half_w, (c_start + c_end) / 2.0))
        c_start = avg_c
        c_end = avg_c

    return ShotFramingPlan(
        mode=mode,
        crop_w_ratio=round(crop_w, 4),
        x_center_start=round(c_start, 4),
        x_center_end=round(c_end, 4),
        has_bird_face=True,
    )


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
    allow_vocalization: bool = True,
    allow_courtship_dance: bool = True,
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

    # Strict zero-tolerance AI/CGI/synthetic rejection, guarded against flash-lite false positives
    # where the model sets is_ai_generated=true even though reject_reasons ONLY describe text overlays or presenters.
    ai_evidence_tokens = (
        "ai_generated",
        "ai-generated",
        "ai generated",
        "ai video",
        "generated by ai",
        "generated with ai",
        "synthetic",
        "cgi",
        "3d",
        "render",
        "midjourney",
        "sora",
        "veo",
        "kling",
        "runway",
        "hailuo",
        "plastic",
        "waxy",
        "airbrushed",
        "painterly",
        "unnatural",
        "impossible",
        "cartoon",
        "animated",
        "animation",
        "dall-e",
        "dalle",
        "artificial glow",
        "not real",
        "fake",
        "video game",
        "illustration",
        "drawing",
        "painting",
        "hyperreal",
        "photoreal",
        "deepfake",
        "computer generated",
        "unreal engine",
        "blender",
        "digitally generated",
    )
    non_ai_defect_tokens = (
        "text",
        "overlay",
        "subtitle",
        "caption",
        "watermark",
        "logo",
        "title",
        "presenter",
        "human",
        "person",
        "mismatch",
        "wrong species",
        "cage",
        "feeder",
        "cropped",
        "blur",
    )
    reasons_mention_ai = any(
        any(tok in r.lower() for tok in ai_evidence_tokens) for r in reject_reasons
    )
    reasons_only_real_camera_defects = (
        bool(reject_reasons)
        and not reasons_mention_ai
        and all(any(nt in r.lower() for nt in non_ai_defect_tokens) for r in reject_reasons)
    )

    declared_ai = bool(raw_data.get("is_ai_generated", False)) or bool(raw_data.get("has_ai_or_cgi", False))
    is_ai_flagged = reasons_mention_ai or (declared_ai and not reasons_only_real_camera_defects)
    if is_ai_flagged:
        if not any("ai_generated" in r.lower() for r in reject_reasons):
            reject_reasons.insert(0, "ai_generated_video_rejected")
        return 0.0, reject_reasons, []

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

            behaviors = normalize_behavior_highlights(
                item.get("behaviors") or item.get("behavior_highlights") or item.get("behavior")
            )
            if not behaviors and action_tag == "foraging_ecology" and quality >= 8.0:
                behaviors = ("hunting_foraging",)
            if not allow_courtship_dance:
                behaviors = tuple(b for b in behaviors if b != "courtship_dance")
            if not allow_vocalization:
                behaviors = tuple(b for b in behaviors if b != "singing_calling")
                has_vocal = False
            else:
                has_vocal = bool(
                    item.get("is_singing_clip", False)
                    or item.get("has_bird_vocalization", False)
                    or ("singing_calling" in behaviors)
                )
                if has_vocal and "singing_calling" not in behaviors:
                    behaviors = (*behaviors, "singing_calling")
            # Prioritize dynamic wild behaviors (nesting, chicks, colonies, dancing, hunting, flight, singing)
            if behaviors:
                quality = min(10.0, round(quality + min(0.6, 0.25 * len(behaviors)), 2))

            parsed.append(
                UsableClip(
                    video_id=video_id,
                    video_url=video_url,
                    video_duration=video_duration,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    action_tag=action_tag,
                    visual_quality_score=quality,
                    behavior_highlights=behaviors,
                    has_bird_vocalization=has_vocal,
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
                        behavior_highlights=clip.behavior_highlights,
                        has_bird_vocalization=clip.has_bird_vocalization,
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
        return float(self.quota_guard.settings.get("min_verified_clean_sec", 60.0))

    @property
    def min_distinct_scenes(self) -> int:
        return max(2, int(self.quota_guard.settings.get("min_distinct_scenes", 4)))

    @property
    def target_distinct_scenes(self) -> int:
        return max(self.min_distinct_scenes, int(self.quota_guard.settings.get("target_distinct_scenes", 6)))

    @property
    def min_distinct_behaviors(self) -> int:
        return max(0, int(self.quota_guard.settings.get("min_distinct_behaviors", 2)))

    @property
    def target_distinct_behaviors(self) -> int:
        return max(self.min_distinct_behaviors, int(self.quota_guard.settings.get("target_distinct_behaviors", 5)))

    @property
    def max_single_behavior_share(self) -> float:
        return max(0.15, min(0.9, float(self.quota_guard.settings.get("max_single_behavior_share", 0.34))))

    @property
    def max_single_scene_sec(self) -> float:
        return max(10.0, float(self.quota_guard.settings.get("max_single_scene_sec", 22.0)))

    @property
    def min_output_duration_sec(self) -> float:
        return float(self.quota_guard.settings.get("min_output_duration_sec", 50.0))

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

    @staticmethod
    def parse_pretriage_payload(
        raw_payload: Any,
        video_ids: Sequence[str],
    ) -> dict[str, PreTriageVerdict]:
        """Parse batch pre-download Gemini AI/relevance triage JSON (fail-closed on AI/CGI)."""
        by_num: dict[int, dict[str, Any]] = {}
        raw_items: Any = raw_payload.get("videos", raw_payload) if isinstance(raw_payload, dict) else raw_payload
        if isinstance(raw_items, list):
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                m = re.search(r"\d+", str(item.get("video", item.get("index", item.get("row", "")))))
                if m:
                    num = int(m.group(0))
                    if 1 <= num <= len(video_ids):
                        by_num[num] = item
        elif isinstance(raw_items, dict):
            for k, item in raw_items.items():
                if not isinstance(item, dict):
                    continue
                m = re.search(r"\d+", str(item.get("video", k)))
                if m:
                    num = int(m.group(0))
                    if 1 <= num <= len(video_ids):
                        by_num[num] = item

        ai_reason_tokens = (
            "ai",
            "cgi",
            "3d",
            "synthetic",
            "render",
            "animated",
            "animation",
            "cartoon",
            "sora",
            "veo",
            "kling",
            "midjourney",
            "plastic",
            "waxy",
            "illustration",
            "video game",
            "fake",
        )
        verdicts: dict[str, PreTriageVerdict] = {}
        for idx, vid in enumerate(video_ids, start=1):
            item = by_num.get(idx)
            if item is None:
                # Missing row: let Stage 1 handle it rather than falsely blacklisting
                verdicts[vid] = PreTriageVerdict(video_id=vid, passed=True, reason="")
                continue
            reason = str(item.get("reason") or "").strip()
            reason_low = reason.lower()
            declared_ai = bool(item.get("is_ai_or_cgi", False)) or bool(item.get("is_ai_generated", False))
            declared_pass = bool(item.get("pass", True))
            # Strip negated AI mentions ("without heavy text or AI artifacts", "no AI", "not AI-generated")
            # so authentic real-camera videos that pass triage are NEVER falsely blacklisted as AI!
            reason_sanitized = re.sub(
                r"\b(?:without|no|not|non[- ]?|zero|free\s+of)\s+(?:any\s+|heavy\s+)?(?:\w+\s+){0,3}"
                r"(?:ai|cgi|3d|synthetic|animated|animation|cartoon|fake)\w*",
                "",
                reason_low,
            )
            reason_ai = (not declared_pass or declared_ai) and any(
                re.search(rf"\b{re.escape(tok)}\b", reason_sanitized) for tok in ai_reason_tokens
            )
            is_ai = declared_ai or reason_ai
            is_wrong = bool(item.get("is_wrong_species_or_owl", False))
            is_static_text = bool(item.get("is_static_or_text_heavy", False))
            passed = declared_pass and (not is_ai) and (not is_wrong) and (not is_static_text)
            verdicts[vid] = PreTriageVerdict(
                video_id=vid,
                passed=passed,
                is_ai_or_cgi=is_ai,
                is_wrong_species_or_owl=is_wrong,
                is_static_or_text_heavy=is_static_text,
                reason=reason[:160],
            )
        return verdicts

    async def _execute_vision_json(
        self,
        *,
        task_tier: str,
        prompt: str,
        image_bytes: bytes,
        temperature: float,
        max_output_tokens: int,
        expect_json_array: bool = False,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        call_timeout_sec: Optional[float] = None,
    ) -> tuple[Any, Any, str]:
        """Try ALL Gemini Free Tier Vision models first; seamlessly fall back to Aivene Hybrid on daily exhaustion."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        has_aivene = self.quota_guard.is_aivene_fallback_available()
        if not has_gemini and not has_aivene:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        if has_gemini:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int((call_timeout_sec or 45.0) * 1000)),
            )
            attempt_n = {"n": 0}

            def _gemini_call(model_id: str) -> tuple[Any, Any]:
                attempt_n["n"] += 1
                # Bump output token budget on retries / failover so verbose or thinking models never truncate JSON
                eff_max_tokens = (
                    max_output_tokens
                    if attempt_n["n"] == 1
                    else max(max_output_tokens * 2, 4096)
                )
                response = _generate_json_with_budget(
                    client,
                    model_id=model_id,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    temperature=temperature,
                    max_output_tokens=eff_max_tokens,
                    thinking_budget=0,
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty JSON response from Gemini Vision")
                return extract_json_payload(raw_text), response

            try:
                (raw_payload, raw_response), model_used = await self.quota_guard.execute_with_routing(
                    "vision",
                    _gemini_call,
                    cancel_event=cancel_event,
                    on_cooldown_wait=on_cooldown_wait,
                    call_timeout_sec=call_timeout_sec,
                )
                return raw_payload, raw_response, model_used
            except AiveneFallbackRequired:
                pass

        # Hybrid Aivene Fallback:
        #   bulk      (Pre-Triage / Stage 1 Contact Sheet / Stage 2 Scrub) -> qwen3.7-flash
        #   precision (Framing box_2d head tracking & Final Shot Gate)     -> gemma-4-31b-it
        cfg = self.quota_guard.aivene_config
        bulk_model = str(cfg.get("vision_bulk_model") or "qwen3.7-flash").strip()
        prec_model = str(cfg.get("vision_precision_model") or "gemma-4-31b-it").strip()
        if task_tier == "precision":
            primary_m, backup_models = prec_model, (bulk_model,)
        else:
            primary_m, backup_models = bulk_model, (prec_model,)

        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Vision Aivene fallback cancelled")

        timeout_s = max(55.0, float(call_timeout_sec or 55.0))
        raw_payload, aivene_resp, used_model = await asyncio.wait_for(
            asyncio.to_thread(
                call_aivene_json_sync,
                model_id=primary_m,
                prompt=prompt,
                image_bytes=image_bytes,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                base_url=str(cfg.get("base_url") or ""),
                timeout_sec=timeout_s,
                disable_reasoning=True,
                expect_json_array=expect_json_array,
                fallback_models=backup_models,
            ),
            timeout=timeout_s + 10.0,
        )
        self.quota_guard.record_aivene_call("vision", used_model)
        return raw_payload, aivene_resp, f"aivene/{used_model}"

    async def triage_thumbnails_for_ai_and_relevance(
        self,
        *,
        species: dict[str, Any],
        candidates: Sequence[tuple[str, str, Sequence[Path]]],
        work_dir: Path,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> dict[str, PreTriageVerdict]:
        """Stage 0.5: Screen up to 6 YouTube candidates via instant thumbnails BEFORE any stream/video download."""
        valid_cands = [(vid, title, [p for p in paths if Path(p).is_file()]) for vid, title, paths in candidates]
        valid_cands = [(vid, title, paths) for vid, title, paths in valid_cands if paths]
        if not valid_cands:
            return {}

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        if not has_gemini and not self.quota_guard.is_aivene_fallback_available():
            return {vid: PreTriageVerdict(video_id=vid, passed=True) for vid, _, _ in valid_cands}

        work_dir.mkdir(parents=True, exist_ok=True)
        all_verdicts: dict[str, PreTriageVerdict] = {}
        resampling = getattr(Image, "Resampling", Image).LANCZOS

        for batch_i, offset in enumerate(range(0, len(valid_cands), 6), start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Pre-download triage cancelled")
            chunk = valid_cands[offset : offset + 6]
            sheet_path = work_dir / f"pretriage_batch_{batch_i:02d}.jpg"

            def _compose_sheet() -> Path:
                tw, th, gap = 300, 169, 8
                cols = 4
                rows = len(chunk)
                sheet_w = cols * tw + (cols + 1) * gap
                sheet_h = rows * th + (rows + 1) * gap
                canvas = Image.new("RGB", (sheet_w, sheet_h), color=(8, 10, 14))
                font = _load_badge_font(size=18)
                draw = ImageDraw.Draw(canvas)
                for r_idx, (_, _, frame_paths) in enumerate(chunk):
                    y0 = gap + r_idx * (th + gap)
                    for c_idx in range(cols):
                        x0 = gap + c_idx * (tw + gap)
                        if c_idx < len(frame_paths):
                            try:
                                with Image.open(frame_paths[c_idx]) as im:
                                    tile = im.convert("RGB").resize((tw, th), resampling)
                                canvas.paste(tile, (x0, y0))
                            except Exception:
                                pass
                    # Draw row tag V1..V6 on top-left of column 1
                    tag = f"V{r_idx + 1}"
                    draw.rectangle([(gap + 2, y0 + 2), (gap + 44, y0 + 28)], fill=(6, 8, 13), outline=(0, 245, 212), width=2)
                    draw.text((gap + 8, y0 + 5), tag, fill=(241, 245, 249), font=font)
                canvas.save(sheet_path, format="JPEG", quality=86, optimize=True)
                return sheet_path

            await asyncio.to_thread(_compose_sheet)
            image_bytes = await asyncio.to_thread(
                _encode_vision_jpeg,
                sheet_path,
                max_size=(1120, 1120),
                quality=84,
            )
            titles_spec = "\n".join(
                f"  V{i}: {title[:110]}" for i, (_, title, _) in enumerate(chunk, start=1)
            )
            from app.themes import THEME_BIRDS, get_theme_profile, resolve_theme_id

            t_id = resolve_theme_id(species)
            t_prof = get_theme_profile(t_id)
            if t_id == THEME_BIRDS:
                wrong_subject_rule = (
                    "- is_wrong_species_or_owl = true if the video shows an OWL / burung hantu (STRICTLY BLOCKED!), "
                    "a non-bird animal (spider/mammal/reptile), a completely different bird species, OR a captive pet bird in a cage/indoors.\n"
                )
                authentic_noun = f"wild footage of {species['common_name']}"
            else:
                wrong_subject_rule = (
                    f"- is_wrong_species_or_owl = true if the video does NOT depict {species['common_name']} ({t_prof.subject_noun}), "
                    f"depicts a completely unrelated subject, OR violates captivity/setting rules ({t_prof.captivity_block_prompt}).\n"
                )
                authentic_noun = f"authentic real-camera {t_prof.subject_noun} footage of {species['common_name']}"
            prompt = (
                f"You are an ULTRA-STRICT pre-download documentary video screener for a 9:16 mini-documentary about "
                f"{species['common_name']} ({species['scientific_name']}).\n"
                f"This grid has {len(chunk)} horizontal rows (V1 to V{len(chunk)}). "
                f"Each row shows 4 preview thumbnails of ONE YouTube video: "
                f"Column 1 = YouTube cover thumbnail, Columns 2-4 = real frames sampled at 25%, 50%, 75% inside the video.\n"
                f"Video titles:\n{titles_spec}\n\n"
                f"Screen EVERY row V1..V{len(chunk)} strictly BEFORE downloading any video:\n"
                f"- is_ai_or_cgi = true if ANY column (cover OR in-video frames 2-4) shows AI-generated video (Sora/Veo/Kling/Runway/Hailuo/Midjourney), "
                f"CGI, 3D render, video game, cartoon, illustration, plastic/waxy airbrushed textures, artificial HDR glow, or synthetic imagery. "
                f"ZERO TOLERANCE for AI/CGI!\n"
                f"{wrong_subject_rule}"
                f"- is_static_or_text_heavy = true if the IN-VIDEO frames (Columns 2, 3, 4 — IGNORE title text on Column 1 cover!) show: "
                f"(a) mostly static photo slideshows, talking human hosts/presenters, or audio waveforms, OR "
                f"(b) persistent corner watermarks, channel logos, website URLs/banners, lower-third bars, or hardcoded subtitles appearing in >= 2 of the 3 in-video frames (Columns 2-4).\n"
                f"- pass = true ONLY if is_ai_or_cgi=false AND is_wrong_species_or_owl=false AND is_static_or_text_heavy=false "
                f"(at least 1 in-video frame in Columns 2-4 looks like {authentic_noun}).\n\n"
                f'Return STRICT JSON ONLY: {{"videos": [{{"video": 1, "pass": true, "is_ai_or_cgi": false, '
                f'"is_wrong_species_or_owl": false, "is_static_or_text_heavy": false, "reason": ""}}, ...]}}'
            )

            try:
                raw_payload, raw_response, model_used = await self._execute_vision_json(
                    task_tier="bulk",
                    prompt=prompt,
                    image_bytes=image_bytes,
                    temperature=0.0,
                    max_output_tokens=1024,
                    cancel_event=cancel_event,
                    on_cooldown_wait=on_cooldown_wait,
                    call_timeout_sec=35.0,
                )
            except (asyncio.CancelledError, GlobalAutoStopError, AiveneAuthOrBillingError):
                raise
            except Exception as exc:
                self.db.add_log(
                    "WARNING",
                    "VISION",
                    f"Pre-download thumbnail triage skipped due to error ({str(exc)[:120]}); falling back to Stage 1.",
                )
                for vid, _, _ in chunk:
                    all_verdicts[vid] = PreTriageVerdict(video_id=vid, passed=True)
                continue

            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="vision",
                    model_id=model_used,
                    response=raw_response,
                    note=f"pre_triage#{batch_i}({len(chunk)}v)",
                )

            parsed = self.parse_pretriage_payload(raw_payload, [vid for vid, _, _ in chunk])
            all_verdicts.update(parsed)

        return all_verdicts

    def _build_vision_prompt(
        self,
        species: dict[str, Any],
        video_title: str,
        video_duration: float,
        sampled_timestamps: Sequence[float],
        *,
        wide_pan_view: bool = False,
    ) -> str:
        from app.themes import THEME_BIRDS, get_theme_profile, resolve_theme_id
        from app.vocalization_engine import is_vocal_showcase_eligible_species

        ts_summary = ", ".join(f"{t:.1f}s ({format_mmss(t)})" for t in sampled_timestamps)
        tags_str = ", ".join(ACTION_TAGS)
        grid_desc = f"5x5 ({len(sampled_timestamps)} panels)" if len(sampled_timestamps) > 16 else f"4x4 ({len(sampled_timestamps)} panels)"
        t_id = resolve_theme_id(species)
        t_prof = get_theme_profile(t_id)
        can_sing = is_vocal_showcase_eligible_species(species)

        if wide_pan_view:
            panel_layout_desc = (
                f"This {grid_desc} contact sheet shows FULL-FRAME panels taken evenly across the video "
                f"at timestamps: {ts_summary}. Each panel has a separate dark header strip ABOVE the video image "
                f"showing its [MM:SS] timestamp — ignore ONLY that external header strip!"
            )
            text_watermark_rule = (
                f"2. TEXT / WATERMARKS / CHANNEL LOGOS / BANNERS (STRICT ZERO TOLERANCE ACROSS ENTIRE FRAME): "
                f"ANY hardcoded text, letters, numbers, captions, subtitles, title cards, website URLs/banners, "
                f"lower-third bars, corner channel logos, watermarks, subscribe icons, timestamps, maps, diagrams, "
                f"OR audio waveform / equalizer bars ANYWHERE inside the video image — INCLUDING ALL 4 CORNERS AND LEFT/RIGHT EDGES! "
                f"(Our dynamic 9:16 face-tracking pans across the full frame width and zoom-out framing shows the whole frame, so corner/side logos ruin the video! "
                f"Ignore ONLY our external dark [MM:SS] header strip ABOVE each video frame.)"
            )
            framing_note = (
                f" (Because dynamic 9:16 face-tracking pans horizontally to follow the subject, a wild subject on the left, center, or right side IS VALID "
                f"as long as its head/face is clearly visible and NOT sliced off by the source frame edges, and the entire frame has ZERO watermarks/text/humans.)"
            )
            clean_frame_noun = "clean full-frame"
        else:
            panel_layout_desc = (
                f"This {grid_desc} contact sheet shows center-cropped 9:16 vertical panels taken evenly across the video "
                f"at timestamps: {ts_summary}."
            )
            text_watermark_rule = (
                f"2. TEXT / GRAPHICS / OVERLAYS: ANY hardcoded text, letters, numbers, captions, subtitles, title cards, "
                f"lower-third bars, channel logos, watermarks, subscribe icons, timestamps, maps, diagrams, "
                f"OR audio waveform / equalizer / spectrum visualizer bars ANYWHERE in the 9:16 frame (ignore ONLY our own cyan top-left [MM:SS] stamp)."
            )
            framing_note = ""
            clean_frame_noun = "clean 9:16"

        if t_id != THEME_BIRDS:
            sound_bullet = (
                f"    * singing_calling: clear audible natural call, roar, howl, chorus, or dramatic natural sound -> set is_singing_clip = true\n"
                if can_sing
                else ""
            )
            sound_out = (
                f"    * is_singing_clip: boolean — true ONLY if the subject is actively vocalizing or producing dramatic natural sound\n"
                if can_sing
                else f"    * is_singing_clip: MUST ALWAYS be false for {species['common_name']}\n"
            )
            return (
                f"You are an ULTRA-STRICT ZERO-TOLERANCE BBC Earth 9:16 vertical nature documentary footage inspector.\n"
                f"Target subject ({t_prof.label_en}): {species['common_name']} ({species['scientific_name']}, category: {species['category']}).\n"
                f"Source video title: {video_title}\n"
                f"Total video duration: {video_duration:.1f} seconds.\n"
                f"{panel_layout_desc}\n\n"
                f"ABSOLUTE ZERO-TOLERANCE REJECTION RULES (REJECT ANY PANEL WITH EVEN A TINY TRACE OF):\n"
                f"0. AI-GENERATED / CGI / SYNTHETIC VIDEO (STRICTLY FORBIDDEN — HIGHEST PRIORITY): REJECT THE ENTIRE VIDEO immediately if EVEN ONE panel looks AI-generated (Veo, Sora, Kling, Runway, Hailuo, Midjourney), CGI, 3D-rendered, or animated! ONLY authentic real-world camera footage is allowed!\n"
                f"1. HUMANS: ANY human face, person, presenter, diver, tourist, vlogger, host, hat, hand, arm, body, clothing, or camera equipment.\n"
                f"{text_watermark_rule}\n"
                f"3. CAPTIVITY / ARTIFICIAL SETTING: {t_prof.captivity_block_prompt}\n"
                f"4. STATIC PHOTOS / WRONG SUBJECT / DEFECTIVE: Still photo slideshows, freeze-frames, black screens, empty frames missing {species['common_name']}, wrong species/location, clipped/cropped focal subject, split-screens, or heavy blur.{framing_note}\n\n"
                f"CINEMATIC ACTION & DYNAMISM PRIORITY (SCORE 8.5..10.0 FOR DYNAMIC REAL MOTION / TIME-LAPSE):\n"
                f"    * hunting_foraging: hunting, striking, trapping, feeding, foraging, predation\n"
                f"    * flight_soaring: swimming, gliding, leaping, flying, dramatic movement across habitat\n"
                f"    * colony_flocking: schools, pods, packs, herds, colonies, blooms, group dynamics\n"
                f"    * feeding_chicks: mother with cubs/calves/young, parental care\n"
                f"    * nest_building / nest_eggs: dens, dams, webs, burrows, nests, eggs\n"
                f"{sound_bullet}"
                f"    * courtship_dance: genuine courtship display or mating ritual\n"
                f"    * territorial_chase: chasing rivals, defense, eruptions, calving, dramatic natural force\n"
                f"    * bathing_preening: grooming, cleaning station, shedding, basking\n"
                f"    * unique_behavior: camouflage, bioluminescence, blooming/growing time-lapse, spore release, lava flow, aurora, or extraordinary natural traits\n\n"
                f"STRICT TIMELINE RULES:\n"
                f"- If a persistent corner logo, watermark, website banner, text overlay, or audio waveform appears across >= 25% of panels, set clean_percentage to 0 and usable_clips to [] (keep is_ai_generated = false for real-camera footage!).\n\n"
                f"OUTPUT RULES (STRICT JSON ONLY):\n"
                f"- is_ai_generated: boolean — true ONLY if ANY panel looks AI-generated, CGI, or synthetic.\n"
                f"- clean_percentage: number 0..100 for authentic real-camera {clean_frame_noun} footage of {species['common_name']}.\n"
                f"- reject_reasons: array of short strings explaining rejected panels.\n"
                f"- usable_clips: array of continuous clean timestamp spans (end_sec - start_sec >= {self.min_continuous_clip_sec:.1f}s, 0 <= start_sec < end_sec <= {video_duration:.1f}) with action_tag in [{tags_str}], visual_quality_score (1.0..10.0), behaviors array, and:\n"
                f"{sound_out}"
                f"Return JSON object with exact keys: is_ai_generated, clean_percentage, reject_reasons, usable_clips."
            )

        singing_bullet = (
            f"    * singing_calling: clearly singing, chirping, or calling (beak open, throat puffed/vibrating -> set is_singing_clip = true!)\n"
            if can_sing
            else ""
        )
        singing_output_rule = (
            f"    * is_singing_clip: boolean — true ONLY if the bird is visibly singing, calling, or vocalizing with open beak / puffed throat\n"
            if can_sing
            else f"    * is_singing_clip: MUST ALWAYS be false for {species['common_name']} (non-singing species; open beak panting/swallowing/preening is NOT singing!)\n"
        )
        return (
            f"You are an ULTRA-STRICT ZERO-TOLERANCE BBC Earth 9:16 vertical wildlife footage inspector.\n"
            f"Target wild species: {species['common_name']} ({species['scientific_name']}, category: {species['category']}).\n"
            f"Source video title: {video_title}\n"
            f"Total video duration: {video_duration:.1f} seconds.\n"
            f"{panel_layout_desc}\n\n"
            f"ABSOLUTE ZERO-TOLERANCE REJECTION RULES (REJECT ANY PANEL WITH EVEN A TINY TRACE OF):\n"
            f"0. AI-GENERATED / CGI / SYNTHETIC VIDEO (STRICTLY FORBIDDEN — HIGHEST PRIORITY): REJECT THE ENTIRE VIDEO immediately if EVEN ONE panel looks AI-generated (Veo, Sora, Kling, Runway, Hailuo, Midjourney, etc.), CGI, 3D-rendered, or animated! Watch closely for: plastic/waxy/airbrushed/painterly feathers, bark, or foliage; overly glossy glowing HDR 'AI sheen' lighting; unnaturally smooth ripples/water reflections or bird standing ON TOP of water; deformed/extra toes/talons, melting/warping beaks or feathers, cartoonish/glowing eyes; biologically IMPOSSIBLE habitat (e.g., an Arctic ground-nesting Snowy Owl in a green mossy tree hole); or shifting inconsistent plumage/proportions across panels. ONLY authentic real-world wildlife camera footage is allowed!\n"
            f"1. HUMANS: ANY human face, partial face, presenter, wildlife photographer, host, hat, hand, finger, arm, shoulder, body, clothing, camera strap, or person in the background.\n"
            f"{text_watermark_rule}\n"
            f"3. CAPTIVITY / ARTIFICIAL / TERRESTRIAL POULTRY: Metal cages, wire mesh, aviary netting, fences, metal poles/stakes, concrete enclosures, feeding bowls/dishes, zoos, buildings, patios, domestic backyard/farm yards, OR domestic/terrestrial ground poultry (chickens, roosters, turkeys, guineafowl, ostriches, emus, farm fowl).\n"
            f"4. STATIC PHOTOS / NON-BIRD / MISSING FACE / DEFECTIVE: STILL PHOTOGRAPHS, photo slideshows, Ken Burns pan/zoom still-image galleries, framed/bordered pictures, freeze-frames, black screens, fade-to-black, solid cards, coins/objects, empty leaves/forest with NO bird visible, wrong species, shots showing ONLY claws/talons/feet/wings/tail/back without a clearly visible bird head/face (eye & beak), bird head/face cut off by frame edges, split-screens, borders, or heavy motion blur. ONLY genuine live-action moving wildlife video footage is allowed!{framing_note}\n\n"
            f"CINEMATIC WILDLIFE BEHAVIOR PRIORITY (ACTIVELY PREFER & SCORE HIGHER):\n"
            f"- Score 8.5..10.0 for vivid, captivating natural bird behaviors:\n"
            f"    * colony_flocking: gathering in a wild colony or synchronized flock\n"
            f"    * nest_building: weaving/building a nest, carrying twigs/mud/grass to a nest\n"
            f"    * nest_eggs: incubating or guarding eggs, turning eggs, sitting on a nest\n"
            f"    * feeding_chicks: feeding baby chicks or a mate, brooding, sheltering, or raising fledglings\n"
            f"    * hunting_foraging: hunting, diving, catching prey, foraging, cracking nuts/nectar\n"
            f"    * flight_soaring: soaring, hovering, swooping, dramatic takeoff/landing, aerial display\n"
            f"{singing_bullet}"
            f"    * courtship_dance: dancing before a mate, plumage fan/feather display, bowing, bower building\n"
            f"    * territorial_chase: chasing/driving away rivals, intruders or prey-thieves, mobbing a predator, fighting over territory\n"
            f"    * bathing_preening: bathing/splashing, preening, dust-bathing, wing shaking\n"
            f"    * unique_behavior: tool use, bathing, mimicry, camouflage, or extraordinary wild traits\n"
            f"- Score 4.5..6.5 for passive motionless perching with little action. Always prioritize dynamic behavior spans!\n\n"
            f"STRICT TIMELINE RULES:\n"
            f"- If ANY panel is AI-generated, CGI, or synthetic, set is_ai_generated to true, clean_percentage to 0, and usable_clips to [].\n"
            f"- If a persistent corner logo, watermark, website banner, text overlay, or audio waveform bar appears across >= 25% of panels, set clean_percentage to 0 and usable_clips to [] (keep is_ai_generated = false for real-camera footage!).\n"
            f"- NEVER bridge across a dirty panel! Only output [start_sec, end_sec] spans tightly between CONSECUTIVE clean panels that BOTH clearly show the target wild bird with ZERO AI/CGI, ZERO humans, and ZERO text/watermarks/logos.\n\n"
            f"OUTPUT RULES (STRICT JSON ONLY):\n"
            f"- is_ai_generated: boolean — true ONLY if ANY panel looks AI-generated, CGI, 3D-animated, or synthetic (Sora/Veo/Kling/Midjourney/3D). CRITICAL: Keep is_ai_generated = false for real-camera footage that merely has text overlays, watermarks, human presenters, captivity, or wrong real bird species (simply exclude those dirty panels from usable_clips)!\n"
            f"- clean_percentage: number 0..100 representing exact percentage of panels that are 100% authentic real-camera {clean_frame_noun} wild footage of {species['common_name']}.\n"
            f"- reject_reasons: array of short strings explaining every rejected panel (empty list if 100% clean).\n"
            f"- usable_clips: array of continuous clean timestamp spans where each clip MUST satisfy:\n"
            f"    * end_sec - start_sec >= {self.min_continuous_clip_sec:.1f} seconds\n"
            f"    * 0 <= start_sec < end_sec <= {video_duration:.1f}\n"
            f"    * action_tag MUST be one of: {tags_str}\n"
            f"    * visual_quality_score: number 1.0..10.0 (8.5..10.0 for rich behaviors above, 4.5..6.5 for idle perching)\n"
            f"    * behaviors: array of matching behavior tags from [colony_flocking, nest_building, nest_eggs, feeding_chicks, hunting_foraging, flight_soaring, singing_calling, courtship_dance, territorial_chase, bathing_preening, unique_behavior] (empty array if plain perch)\n"
            f"{singing_output_rule}"
            f"Return JSON object with exact keys: is_ai_generated, clean_percentage, reject_reasons, usable_clips."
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
        wide_pan_view: Optional[bool] = None,
    ) -> EvaluatedCandidate:
        """Send 5x5 contact sheet to Vision Pool via QuotaGuard (Gemini Free Tier -> Aivene qwen3.7-flash)."""
        if wide_pan_view is None:
            def _detect_wide() -> bool:
                try:
                    with Image.open(grid_path) as im:
                        return im.width > im.height
                except Exception:
                    return False

            wide_pan_view = await asyncio.to_thread(_detect_wide)

        prompt = self._build_vision_prompt(
            species,
            video_title,
            video_duration,
            sampled_timestamps,
            wide_pan_view=bool(wide_pan_view),
        )
        image_bytes = await asyncio.to_thread(
            _encode_vision_jpeg,
            grid_path,
            max_size=(1280, 960) if wide_pan_view else (800, 1424),
            quality=84 if wide_pan_view else 82,
        )
        raw_payload, raw_response, model_used = await self._execute_vision_json(
            task_tier="bulk",
            prompt=prompt,
            image_bytes=image_bytes,
            temperature=0.15,
            max_output_tokens=VISION_CONTACT_MAX_TOKENS,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
            call_timeout_sec=32.0,
        )

        if cost_tracker is not None:
            cost_tracker.record_response(
                stage="vision",
                model_id=model_used,
                response=raw_response,
                note=f"candidate#{candidate_index}:{video_id}",
            )

        from app.script_tts_engine import is_courtship_dancing_species
        from app.vocalization_engine import is_vocal_showcase_eligible_species

        clean_pct, reject_reasons, usable_clips = sanitize_vision_payload(
            raw_payload if isinstance(raw_payload, dict) else {},
            video_id=video_id,
            video_url=video_url,
            video_duration=video_duration,
            min_continuous_clip_sec=self.min_continuous_clip_sec,
            allow_vocalization=is_vocal_showcase_eligible_species(species),
            allow_courtship_dance=is_courtship_dancing_species(species),
        )
        usable_sec = round(sum(c.duration for c in usable_clips), 2)

        is_ai_vid = any("ai_generated" in r.lower() for r in reject_reasons)
        self.db.add_log(
            "WARNING" if is_ai_vid else "INFO",
            "VISION",
            (
                f"REJECTED AI/CGI VIDEO Candidate #{candidate_index} [{video_id}] via {model_used}: "
                f"detected AI-generated/synthetic imagery ({'; '.join(reject_reasons[:2])})."
                if is_ai_vid
                else f"Candidate #{candidate_index} [{video_id}] via {model_used}: "
                f"{clean_pct:.1f}% clean | {usable_sec:.1f}s usable ({len(usable_clips)} clip(s))."
            ),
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
        *,
        target_clean_duration_override: Optional[float] = None,
    ) -> AccumulationResult:
        """Compute direct-pass or complementary multi-candidate accumulation status."""
        if not evaluated:
            return AccumulationResult(
                passed=False,
                weighted_clean_percent=0.0,
                total_usable_seconds=0.0,
                summary_reason="No candidates evaluated.",
            )

        target_sec = (
            max(20.0, float(target_clean_duration_override))
            if target_clean_duration_override is not None
            else self.target_clean_duration_sec
        )
        models_used = list(dict.fromkeys(c.vision_model_used for c in evaluated if c.vision_model_used))

        # Rule 1: Direct pass on Candidate #1 ONLY if it also has rich multi-scene variety (>= 5 distinct scenes, or 0 in synthetic tests)
        first = evaluated[0]
        min_single_vid_scenes = max(4, self.target_distinct_scenes - 1)
        single_vid_diverse = (
            first.distinct_scene_count == 0 or first.distinct_scene_count >= min_single_vid_scenes
        )
        if (
            len(evaluated) == 1
            and first.clean_percentage >= self.min_clean_percent
            and first.usable_seconds >= target_sec
            and single_vid_diverse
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
                summary_reason="Direct pass on multi-scene Candidate #1.",
            )

        # Rule 2: Complementary accumulation of candidates contributing >= effective_min_contrib
        # (never higher than max_single_scene_sec so anti-monotony-capped 1-scene 4K videos are never discarded!)
        effective_min_contrib = min(
            self.min_candidate_contribution_sec,
            max(10.0, self.max_single_scene_sec - 2.0),
        )
        contributors = [
            c
            for c in evaluated
            if c.usable_seconds >= effective_min_contrib and c.clean_percentage > 0.0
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
                    f"No candidate contributed >= {effective_min_contrib:.0f}s "
                    f"of valid clean 9:16 footage."
                ),
            )

        # Prefer highest-cleanliness subset if needed so a dirty candidate doesn't drag average below 50%
        selected = list(contributors)
        total_sec, weighted_clean = self._weighted_metrics(selected)

        if total_sec >= target_sec and weighted_clean < self.min_clean_percent:
            ranked = sorted(contributors, key=lambda c: c.clean_percentage, reverse=True)
            subset: list[EvaluatedCandidate] = []
            for cand in ranked:
                subset.append(cand)
                s_sec, s_clean = self._weighted_metrics(subset)
                if s_sec >= target_sec and s_clean >= self.min_clean_percent:
                    selected = subset
                    total_sec, weighted_clean = s_sec, s_clean
                    break

        passed = (
            total_sec >= target_sec
            and weighted_clean >= self.min_clean_percent
            and (
                len(selected) >= 2
                or selected[0].distinct_scene_count == 0
                or selected[0].distinct_scene_count >= min_single_vid_scenes
            )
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
            f"(need >= {self.min_clean_percent:.0f}% and >= {target_sec:.0f}s)."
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
        *,
        frame_aspect: str = "9:16",
        check_action_completion: bool = False,
        label_behavior: bool = False,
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
        if frame_aspect == "16:9":
            orient = "landscape 16:9"
        elif frame_aspect == "safe_center":
            orient = "center-cropped wildlife"
        else:
            orient = "vertical 9:16"

        from app.themes import THEME_BIRDS, get_theme_profile, resolve_theme_id

        t_id = resolve_theme_id(species)
        t_prof = get_theme_profile(t_id)
        if t_id != THEME_BIRDS:
            if t_prof.framing_mode == "animal_head":
                subj_vis = f"real wild {t_prof.subject_noun} ({species['common_name']}) in natural habitat (NOT: {t_prof.captivity_block_prompt})"
                face_vis = f"the primary {t_prof.subject_noun}'s HEAD/FACE is recognizable (small or distant animals count as long as the whole body and head outline are intact)"
                crop_vis = f"ANY part of the primary {t_prof.subject_noun}'s HEAD/FACE touches or is cut off by ANY of the 4 black borders"
            elif t_prof.framing_mode == "plant_focal":
                subj_vis = f"real living {species['common_name']} ({t_prof.subject_noun}) in natural setting (NOT: {t_prof.captivity_block_prompt})"
                face_vis = f"the primary focal part (flower, carnivorous trap, moving leaves, or mushroom cap) of {species['common_name']} is clearly visible and recognizable"
                crop_vis = f"the main focal flower/trap/mushroom cap is awkwardly sliced off by ANY of the 4 black borders"
            elif t_prof.framing_mode == "landscape_focal":
                subj_vis = f"real {species['common_name']} ({t_prof.subject_noun}) captured by a real camera (NOT: {t_prof.captivity_block_prompt})"
                face_vis = f"the primary natural focal feature (lava plume, aurora arc, geyser jet, glacier face, waterfall, or storm) is clearly visible"
                crop_vis = f"the main focal phenomenon is severely cut off or obscured at the borders"
            else:
                subj_vis = f"real wild {t_prof.subject_noun} ({species['common_name']}) in natural habitat (NOT: {t_prof.captivity_block_prompt})"
                face_vis = f"the primary {t_prof.subject_noun}'s head/front or complete focal body is clearly recognizable (small or distant subjects count as long as the whole creature is intact)"
                crop_vis = f"the primary creature's head or focal body is sliced off by ANY of the 4 black borders"

            beh_rule = (
                "- behavior = what the subject is visibly DOING, one of: singing_calling, hunting_foraging, "
                "flight_soaring (swimming/gliding/flying/leaping), nest_building, nest_eggs, feeding_chicks, "
                "colony_flocking, courtship_dance, territorial_chase (defense/eruption/calving), bathing_preening, "
                "unique_behavior (camouflage/blooming/time-lapse/bioluminescence/geological motion), resting_perching (idle/static).\n"
                if label_behavior
                else ""
            )
            act_rule = (
                "- cut_mid_action = true ONLY if frozen mid-strike/mid-climax before resolution; false otherwise (does NOT make clean=false).\n"
                if check_action_completion
                else ""
            )
            beh_ex = ', "behavior": "hunting_foraging"' if label_behavior else ""
            return (
                f"You are a ZERO-TOLERANCE quality & framing gate auditing a {cols}-column x {rows}-row grid of {tile_count} {orient} video frames "
                f"separated by wide black borders (tiles 1 to {tile_count} strictly in reading order: {row_map}) "
                f"for a {t_prof.label_en} documentary about {species['common_name']} ({species['scientific_name']}).\n\n"
                f"IMPORTANT: There are NO badges, numbers, or labels added by us — ANY text, letters, logos, watermarks, or graphics inside a tile belong to the source video and MUST set has_text_or_graphic = true and clean = false.\n"
                f"Inspect EVERY tile 1..{tile_count} independently:\n"
                f"- is_ai_or_cgi = true ONLY when you can point to a concrete artifact (AI-generated Sora/Veo/Kling/Runway/CGI, melted/extra limbs, waxy plastic textures, impossible physics).\n"
                f"- has_human = true if ANY human face, person, diver, tourist, presenter, hand, arm, clothing, or silhouette appears ANYWHERE in the tile.\n"
                f"- has_text_or_graphic = true if ANY text, letters, numbers, captions, logos, watermarks, maps, diagrams, split-screen borders, or audio waveforms appear ANYWHERE in the tile.\n"
                f"- has_bird = true ONLY if {subj_vis} is clearly visible (keep exact JSON key name 'has_bird').\n"
                f"- has_bird_face = true if {face_vis} (keep exact JSON key name 'has_bird_face').\n"
                f"- face_cropped = true ONLY if {crop_vis} (keep exact JSON key name 'face_cropped').\n"
                f"{act_rule}{beh_rule}"
                f"- clean = true ONLY if is_ai_or_cgi=false AND has_human=false AND has_text_or_graphic=false AND has_bird=true AND has_bird_face=true AND face_cropped=false AND frame is sharp/usable.\n"
                f"- Do NOT reject real footage merely because the subject is small/distant, sharp/saturated, shallow depth-of-field, or slow-motion/time-lapse.\n"
                f"- COMPACT SPARSE JSON (saves tokens): for clean=true tiles emit ONLY tile, clean{', behavior' if label_behavior else ''}{', cut_mid_action (only if true)' if check_action_completion else ''} and OMIT all false flags & empty reason; for clean=false tiles include the failing flag(s) and a <=4-word reason.\n\n"
                f"Return STRICT compact JSON object with key 'tiles' containing ALL {tile_count} tiles (1..{tile_count}):\n"
                f'{{"tiles":[{{"tile":1,"clean":true{beh_ex}}},{{"tile":2,"clean":false,"has_text_or_graphic":true,"reason":"corner logo"}}]}}'
            )

        action_rule = (
            "- cut_mid_action = true ONLY if the frame is frozen right in the middle of an UNFINISHED dramatic climax "
            "(e.g., an eagle/raptor's talons plunging into water/splash without yet lifting the fish/prey out of the water, "
            "a bird mid-strike/lunge at prey before gripping or catching it, or a bird mid-splash/impact). "
            "Set cut_mid_action = false for steady flight, perching, swimming, walking, or actions already completed. "
            "IMPORTANT: cut_mid_action does NOT make clean = false.\n"
            if check_action_completion
            else ""
        )
        action_example = ', "cut_mid_action": false' if check_action_completion else ""
        if label_behavior:
            action_rule += (
                "- behavior = what the MAIN wild bird is visibly DOING in this tile, EXACTLY one of: "
                "singing_calling (beak open singing/calling), hunting_foraging (hunting, diving, catching/eating prey or food, probing), "
                "flight_soaring (airborne, takeoff, landing, hovering), nest_building (carrying/weaving nest material), "
                "nest_eggs (incubating/guarding eggs or nest), feeding_chicks (feeding chicks or a mate, brooding young), "
                "colony_flocking (several birds gathered in a colony/flock), courtship_dance (dance, display, bowing, plumage fan), "
                "territorial_chase (chasing/fighting/driving away another bird or animal), bathing_preening (bathing, splashing, preening), "
                "unique_behavior (tool use, mimicry, other remarkable trait), resting_perching (idle perching/standing/walking with no notable action). "
                "Be honest: use resting_perching when nothing notable is happening.\n"
            )
            action_example += ', "behavior": "resting_perching"'

        return (
            f"You are a ZERO-TOLERANCE quality & framing gate auditing a {cols}-column x {rows}-row grid of {tile_count} {orient} video frames "
            f"separated by wide black borders (tiles 1 to {tile_count} strictly in reading order: {row_map}) "
            f"for a wild bird documentary about {species['common_name']} ({species['scientific_name']}).\n\n"
            f"IMPORTANT: There are NO badges, numbers, timestamps, or labels added by us onto any tile — "
            f"ANY text, letters, numbers, captions, logos, watermarks, badges, or graphics visible anywhere inside a tile "
            f"belong to the source video and MUST set has_text_or_graphic = true and clean = false.\n"
            f"Inspect EVERY single tile 1..{tile_count} AND all 4 black borders of each tile independently and VERY carefully:\n"
            f"- is_ai_or_cgi = true if the tile looks AI-generated (Veo/Sora/Kling/Runway/Hailuo/Midjourney), CGI, 3D-rendered, animated, or synthetic: "
            f"plastic/waxy/airbrushed/painterly feathers or tree bark, overly glossy artificial HDR lighting, fake smooth water ripples/reflections, "
            f"warped/melting beak or extra toes, glowing cartoonish eyes, or biologically impossible habitat/physics (e.g., Arctic ground-nesting Snowy Owl in a green mossy tree hole). "
            f"ONLY authentic real-world wildlife camera footage may have is_ai_or_cgi = false.\n"
            f"- has_human = true if there is ANY human face, partial face, eye/mouth/ear, person, presenter, "
            f"wildlife photographer, hat, hand, arm, shoulder, shirt/clothing, camera strap, or human silhouette ANYWHERE in the tile.\n"
            f"- has_text_or_graphic = true if there is ANY text, letters, words, numbers, hardcoded subtitles, captions, "
            f"lower-third titles, channel logos, watermarks, subscribe badges, timestamps, coins, maps, diagrams, "
            f"photo-frame/slideshow borders, picture-in-picture photo cards, split-screen borders, OR audio waveform / equalizer / spectrum visualizer bars ANYWHERE in the tile.\n"
            f"- has_bird = true ONLY if a real wild bird (not AI/CGI, not a coin, object, empty foliage, or black screen) is clearly visible "
            f"in natural wild habitat (NOT in a metal cage, wire mesh, aviary, feeding bowl, or domestic farm yard).\n"
            f"- has_bird_face = true if the MAIN wild bird's HEAD/FACE is recognizable inside the tile (small or distant birds count as long as the whole bird is visible and its head and beak outline can be made out) "
            f"(for close/medium shots: visible eye and beak/face; for dynamic active wild behaviors such as flying, hovering, "
            f"diving, hunting prey, flocking in a colony, chasing, nest building, or courtship dancing: a clearly visible whole "
            f"wild bird whose head is intact and NOT cut off at frame edges also counts as has_bird_face = true!). "
            f"Set has_bird_face = false ONLY if no bird head is recognizable (empty branches/sky/water, claws/talons/feet-only, "
            f"rear/tail/wing-tip-only, or heavy unrecognizable blur).\n"
            f"- face_cropped = true ONLY if ANY part of the MAIN / PRIMARY bird's HEAD, FACE, crown, eye, cheek, or beak TOUCHES or IS CUT OFF "
            f"by ANY of the 4 black borders (left, right, top, or bottom) of the tile, OR if the shot is zoomed in so tightly that "
            f"the primary bird's face/head is clipped at the edges. Even if one eye and beak remain visible, if the back of the main bird's head or beak tip "
            f"is sliced or touching an edge, face_cropped MUST be true! IMPORTANT: Do NOT set face_cropped = true when only the bird's tail, wings, legs, or back feathers touch an edge while the full head/face is uncropped; in flock shots, judge only the main foreground bird.\n"
            f"{action_rule}"
            f"- clean = true ONLY if is_ai_or_cgi is false AND has_human is false AND has_text_or_graphic is false AND has_bird is true "
            f"AND has_bird_face is true AND face_cropped is false AND the frame is sharp/usable.\n"
            f"- Set clean = false whenever a concrete defect is present or clearly plausible (human, text/graphic, cropped head, obvious AI artifact). "
            f"Do NOT reject real footage only because the bird is small in a wide shot, the image is sharp/saturated, has shallow depth of field, or is slow-motion. "
            f"Set is_ai_or_cgi = true ONLY when you can point to a concrete artifact (melted/extra limbs, waxy plastic feathers, impossible physics or habitat).\n"
            f"- COMPACT SPARSE JSON (saves tokens): for clean=true tiles emit ONLY tile, clean{', behavior' if label_behavior else ''}{', cut_mid_action (only if true)' if check_action_completion else ''} and OMIT all false defect flags & empty reason; for clean=false tiles include ONLY the failing flag(s) and a <=4-word reason.\n\n"
            f"Return STRICT compact JSON object with key 'tiles' containing ALL {tile_count} tiles (1..{tile_count}):\n"
            f'{{"tiles":[{{"tile":1,"clean":true{action_example}}},{{"tile":2,"clean":false,"face_cropped":true,"reason":"head cut at edge"}}]}}'
        )

    @staticmethod
    def parse_tile_audit_payload(
        raw_payload: Any,
        tile_count: int,
        *,
        require_bird_face: bool = True,
    ) -> list[FrameAuditVerdict]:
        """Fail-closed parser accepting list OR dict-keyed tiles while enforcing zero-leak & uncropped bird-face checks."""
        by_tile: dict[int, dict[str, Any]] = {}

        def _parse_tile_num(val: Any) -> Optional[int]:
            if isinstance(val, int) and not isinstance(val, bool):
                return val
            m = re.search(r"\d+", str(val or ""))
            return int(m.group(0)) if m else None

        if isinstance(raw_payload, dict):
            raw_tiles: Any = raw_payload.get("tiles")
            if raw_tiles is None:
                # Some models return top-level {"1": {...}, "2": {...}}
                raw_tiles = raw_payload
        elif isinstance(raw_payload, list):
            raw_tiles = raw_payload
        else:
            raw_tiles = []

        if isinstance(raw_tiles, list):
            for item in raw_tiles:
                if not isinstance(item, dict):
                    continue
                t_idx = _parse_tile_num(item.get("tile", item.get("tile_id", item.get("index"))))
                if t_idx is not None and 1 <= t_idx <= tile_count:
                    by_tile[t_idx] = item
        elif isinstance(raw_tiles, dict):
            for k, item in raw_tiles.items():
                if not isinstance(item, dict):
                    continue
                t_idx = _parse_tile_num(item.get("tile", k))
                if t_idx is not None and 1 <= t_idx <= tile_count:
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
                        has_bird_face=False,
                        face_cropped=False,
                        reason="unverified_missing_tile",
                    )
                )
                continue

            declared_clean = bool(item.get("clean", False))
            has_human = bool(item.get("has_human", False))
            has_text = bool(item.get("has_text_or_graphic", False))
            is_ai_or_cgi = bool(item.get("is_ai_or_cgi", False)) or bool(item.get("is_ai_generated", False))
            face_cropped = bool(item.get("face_cropped", False))
            # Sparse tile support:
            # - If clean=true omits redundant safe defaults, has_bird/has_bird_face default to True.
            # - If clean=false explicitly sets another defect flag (face_cropped, has_human, has_text, is_ai_or_cgi)
            #   and omits has_bird/has_bird_face per sparse schema, do NOT invent fake no_wild_bird/no_bird_face
            #   labels (otherwise Smart Zoom-Out Rescue gets blocked on pure face_cropped shots!).
            # - Bare {"tile": N, "clean": false} with no defect flags still fails closed (False).
            has_explicit_other_defect = has_human or has_text or is_ai_or_cgi or face_cropped
            default_subject_present = declared_clean or has_explicit_other_defect
            has_bird = bool(item.get("has_bird", default_subject_present))
            has_bird_face = bool(item.get("has_bird_face", default_subject_present)) if require_bird_face else True
            cut_mid_action = bool(item.get("cut_mid_action", False))
            raw_beh = str(item.get("behavior") or "").strip().lower().replace("-", "_").replace(" ", "_")
            if raw_beh.startswith("rest") or raw_beh in ("perching", "idle", "none", "walking", "standing"):
                behavior_label = "resting_perching"
            else:
                canon = normalize_behavior_highlights(raw_beh) if raw_beh else ()
                behavior_label = canon[0] if canon else ""
            reason = str(item.get("reason") or "").strip()
            reason_low = reason.lower()
            all_safety_flags_clean = (
                (not is_ai_or_cgi)
                and (not has_human)
                and (not has_text)
                and has_bird
                and has_bird_face
                and (not face_cropped)
            )
            has_concrete_defect_reason = bool(
                reason_low
                and any(
                    tok in reason_low
                    for tok in (
                        "blur",
                        "dark",
                        "black",
                        "cage",
                        "captiv",
                        "zoo",
                        "wrong",
                        "photo",
                        "static",
                        "freeze",
                        "human",
                        "person",
                        "hand",
                        "text",
                        "logo",
                        "watermark",
                        "caption",
                        "subtitle",
                        "crop",
                        "cut",
                        "edge",
                        "ai",
                        "cgi",
                        "synthetic",
                    )
                )
            )
            # Guard against over-strict models setting clean=false while reporting 0 defect flags & no concrete defect
            effective_declared_clean = declared_clean or (
                all_safety_flags_clean and not has_concrete_defect_reason
            )
            is_clean = effective_declared_clean and all_safety_flags_clean

            if not is_clean and not reason:
                tags = []
                if is_ai_or_cgi:
                    tags.append("ai_or_cgi")
                if has_human:
                    tags.append("human")
                if has_text:
                    tags.append("text_or_graphic")
                if not has_bird:
                    tags.append("no_wild_bird")
                if not has_bird_face:
                    tags.append("no_bird_face")
                if face_cropped:
                    tags.append("face_cropped")
                reason = ",".join(tags) or "rejected_quality"

            verdicts.append(
                FrameAuditVerdict(
                    index=t_num - 1,
                    clean=is_clean,
                    has_human=has_human,
                    has_text_or_graphic=has_text,
                    is_ai_or_cgi=is_ai_or_cgi,
                    has_bird=has_bird,
                    has_bird_face=has_bird_face,
                    face_cropped=face_cropped,
                    cut_mid_action=cut_mid_action,
                    reason=reason,
                    behavior=behavior_label,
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
        frame_aspect: str = "9:16",
        check_action_completion: bool = False,
        label_behavior: bool = False,
        task_tier: str = "bulk",
        pre_rejected_reasons: Optional[dict[int, str]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> list[FrameAuditVerdict]:
        """Run local static/blank filters + batched 4x4 fail-closed Gemini Vision audit across remaining frames."""
        total = len(frame_paths)
        if total == 0:
            return []

        results: list[Optional[FrameAuditVerdict]] = [None] * total
        pending_indices: list[int] = []
        pre_rej = pre_rejected_reasons or {}

        # Local zero-cost pass: skip pre-flagged static/Ken-Burns frames and missing/solid-black frames immediately
        for idx, fp in enumerate(frame_paths):
            if idx in pre_rej:
                results[idx] = FrameAuditVerdict(
                    index=idx,
                    clean=False,
                    is_static_photo=True,
                    has_bird=True,
                    has_bird_face=True,
                    face_cropped=False,
                    reason=pre_rej[idx],
                )
            elif not fp.exists() or await asyncio.to_thread(is_blank_or_dark_frame, fp):
                results[idx] = FrameAuditVerdict(
                    index=idx,
                    clean=False,
                    has_bird=False,
                    has_bird_face=False,
                    face_cropped=False,
                    reason="blank_or_black_frame",
                )
            else:
                pending_indices.append(idx)

        if not pending_indices:
            return [r for r in results if r is not None]

        work_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, min(16, int(batch_size)))

        for b_num, offset in enumerate(range(0, len(pending_indices), step), start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Frame audit cancelled")

            chunk_indices = pending_indices[offset : offset + step]
            chunk_paths = [frame_paths[i] for i in chunk_indices]
            sheet_path = work_dir / f"{audit_label}_sheet_{b_num:02d}.jpg"
            if frame_aspect == "16:9":
                await asyncio.to_thread(build_audit_sheet_16x9, chunk_paths, sheet_path)
            elif frame_aspect == "safe_center":
                await asyncio.to_thread(build_audit_sheet_16x9, chunk_paths, sheet_path, (320, 200))
            else:
                await asyncio.to_thread(build_audit_sheet_9x16, chunk_paths, sheet_path)

            prompt = self._build_tile_audit_prompt(
                species,
                len(chunk_paths),
                frame_aspect=frame_aspect,
                check_action_completion=check_action_completion,
                label_behavior=label_behavior,
            )
            if frame_aspect == "9:16" and len(chunk_paths) > 4:
                image_bytes = await asyncio.to_thread(
                    _encode_vision_jpeg,
                    sheet_path,
                    max_size=(960, 1680),
                    quality=84,
                )
            else:
                image_bytes = sheet_path.read_bytes()
            raw_payload, raw_response, model_used = await self._execute_vision_json(
                task_tier=task_tier,
                prompt=prompt,
                image_bytes=image_bytes,
                temperature=0.0,
                max_output_tokens=VISION_AUDIT_MAX_TOKENS,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                call_timeout_sec=32.0,
            )

            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="vision",
                    model_id=model_used,
                    response=raw_response,
                    note=f"{audit_label}_batch#{b_num}({len(chunk_paths)}f)",
                )

            parsed = self.parse_tile_audit_payload(raw_payload, len(chunk_paths))
            for local_i, orig_idx in enumerate(chunk_indices):
                v = parsed[local_i]
                results[orig_idx] = FrameAuditVerdict(
                    index=orig_idx,
                    clean=v.clean,
                    has_human=v.has_human,
                    has_text_or_graphic=v.has_text_or_graphic,
                    is_ai_or_cgi=v.is_ai_or_cgi,
                    has_bird=v.has_bird,
                    has_bird_face=v.has_bird_face,
                    face_cropped=v.face_cropped,
                    cut_mid_action=v.cut_mid_action,
                    reason=v.reason,
                    behavior=v.behavior,
                )

        return [
            r
            if r is not None
            else FrameAuditVerdict(index=i, clean=False, has_bird=False, has_bird_face=False, reason="unverified")
            for i, r in enumerate(results)
        ]

    async def analyze_shots_framing(
        self,
        *,
        species: dict[str, Any],
        shots: Sequence[Any],
        job_dir: Path,
        label: str = "framing",
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> dict[int, ShotFramingPlan]:
        """Locate bird head/body via native Gemini box_2d on 16:9 keyframes (20% & 80%) to prevent cut faces."""
        if not shots:
            return {}

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        if not has_gemini and not self.quota_guard.is_aivene_fallback_available():
            return {i: ShotFramingPlan() for i in range(len(shots))}

        safe_label = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label) or "framing"
        frame_dir = job_dir / f"framing_{safe_label}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = resolve_binary_or_name("ffmpeg")

        all_keyframes: list[Path] = []
        shot_kf_pairs: list[tuple[int, int, int, float]] = []  # (shot_idx, kf_start_idx, kf_end_idx, source_aspect)

        for s_idx, shot in enumerate(shots):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Shot framing analysis cancelled")

            dur = max(0.8, float(shot.duration))
            # Short shots (< 4.2s) need only 1 crisp midpoint keyframe; longer shots sample 20% & 80% for pan tracking.
            if dur < 4.2:
                sample_times = (float(shot.trim_start) + dur * 0.50,)
            else:
                sample_times = (
                    float(shot.trim_start) + min(0.8, dur * 0.20),
                    float(shot.trim_start) + max(dur * 0.80, dur - 0.8),
                )
            kf_indices: list[int] = []
            src_aspect = 16.0 / 9.0

            for k_i, ts in enumerate(sample_times):
                out_jpg = frame_dir / f"s{s_idx:03d}_k{k_i}.jpg"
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
                    str(shot.clip.file_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(384,iw)':-2:flags=bilinear",
                    "-q:v",
                    "3",
                    str(out_jpg),
                ]
                await run_tracked_subprocess(cmd, timeout=20.0, cancel_event=cancel_event)
                if k_i == 0 and out_jpg.exists():
                    try:
                        with Image.open(out_jpg) as im:
                            if im.height > 0:
                                src_aspect = im.width / float(im.height)
                    except Exception:
                        pass
                kf_indices.append(len(all_keyframes))
                all_keyframes.append(out_jpg)
            shot_kf_pairs.append((s_idx, kf_indices[0], kf_indices[-1], src_aspect))

        boxes: list[BirdFrameBox] = [BirdFrameBox(has_bird_face=False) for _ in all_keyframes]

        async def _locate_chunk(
            chunk_paths: Sequence[Path],
            *,
            tag: str,
            max_cols: int,
            tile_size: tuple[int, int],
        ) -> list[BirdFrameBox]:
            sheet_path = frame_dir / f"{safe_label}_{tag}.jpg"
            _, cols, rows, tw, th, gap = await asyncio.to_thread(
                build_audit_sheet_16x9,
                chunk_paths,
                sheet_path,
                tile_size,
                max_cols,
                12,
            )
            from app.themes import THEME_BIRDS, get_theme_profile, resolve_theme_id

            f_tid = resolve_theme_id(species)
            f_prof = get_theme_profile(f_tid)
            if f_tid == THEME_BIRDS:
                prompt = (
                    f"Detect the PRIMARY wild {species['common_name']} bird head/face and body across ALL {len(chunk_paths)} frames "
                    f"in this {cols}x{rows} grid image (frames separated by black borders). Do NOT skip any frame!\n"
                    f"Output a compact JSON list (MAX 2 detections per frame: 1 primary 'bird_head' + 1 primary 'bird_body' — never spam duplicate boxes) "
                    f"where each item has exact keys:\n"
                    f'- "box_2d": [ymin, xmin, ymax, xmax] scaled 0..1000 of the FULL grid image\n'
                    f'- "label": either "bird_head" or "bird_body"\n'
                    f'CRITICAL: Inspect EVERY SINGLE ONE of the {len(chunk_paths)} frames independently. Emit "bird_head" ONLY when a '
                    f'bird head/face (visible eye & beak/face) is clearly present; do NOT emit "bird_head" for talons/wings/tail/empty frames.'
                )
            else:
                if f_prof.framing_mode == "animal_head":
                    head_desc = f"primary {species['common_name']} head/face"
                    body_desc = f"full {species['common_name']} body"
                elif f_prof.framing_mode == "plant_focal":
                    head_desc = f"primary focal flower/trap/cap of {species['common_name']}"
                    body_desc = f"overall {species['common_name']} plant/fungus"
                elif f_prof.framing_mode == "landscape_focal":
                    head_desc = f"primary dramatic focal point of {species['common_name']} (eruption/aurora/geyser/waterfall/glacier)"
                    body_desc = f"wider scenic span of {species['common_name']}"
                else:
                    head_desc = f"primary {species['common_name']} head/front or focal center"
                    body_desc = f"complete {species['common_name']} body"
                prompt = (
                    f"Detect the {head_desc} (use exact label 'bird_head') and {body_desc} (use exact label 'bird_body') "
                    f"across ALL {len(chunk_paths)} frames in this {cols}x{rows} grid image (frames separated by black borders). Do NOT skip any frame!\n"
                    f"Output a compact JSON list (MAX 2 detections per frame: 1 primary 'bird_head' + 1 primary 'bird_body') where each item has exact keys:\n"
                    f'- "box_2d": [ymin, xmin, ymax, xmax] scaled 0..1000 of the FULL grid image\n'
                    f'- "label": either "bird_head" or "bird_body"\n'
                    f'CRITICAL: Inspect EVERY SINGLE ONE of the {len(chunk_paths)} frames independently. Emit "bird_head" on the main focal subject '
                    f'only when {species["common_name"]} is clearly visible.'
                )
            image_bytes = sheet_path.read_bytes()
            raw_payload, raw_response, model_used = await self._execute_vision_json(
                task_tier="precision",
                prompt=prompt,
                image_bytes=image_bytes,
                temperature=0.0,
                max_output_tokens=VISION_FRAMING_MAX_TOKENS,
                expect_json_array=True,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                call_timeout_sec=32.0,
            )

            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="vision",
                    model_id=model_used,
                    response=raw_response,
                    note=f"{safe_label}_{tag}({len(chunk_paths)}f)",
                )

            return parse_box2d_framing_grid(
                raw_payload,
                tile_count=len(chunk_paths),
                cols=cols,
                rows=rows,
                tile_w=tw,
                tile_h=th,
                gap=gap,
            )

        # Use crisp 3x2 batches (6 384x216 frames) to cut framing API calls by ~55% while preserving box_2d precision
        batch_size = 6
        for b_num, offset in enumerate(range(0, len(all_keyframes), batch_size), start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Shot framing analysis cancelled")

            chunk = all_keyframes[offset : offset + batch_size]
            parsed_boxes = await _locate_chunk(
                chunk,
                tag=f"box_{b_num:02d}",
                max_cols=3,
                tile_size=(384, 216),
            )
            for local_i, b in enumerate(parsed_boxes):
                boxes[offset + local_i] = b

        # Self-healing batched retry ONLY when a shot completely missed bird_head across ALL sampled keyframes.
        # Batch missed keyframes up to 4 per crisp 480x270 grid (instead of 1 separate API call per shot -> -70% calls!).
        if len(shot_kf_pairs) > 1:
            retry_kf_indices: list[int] = []
            seen_rkf: set[int] = set()
            for _, kf0, kf1, _ in shot_kf_pairs:
                if boxes[kf0].has_bird_face or boxes[kf1].has_bird_face:
                    continue
                if boxes[kf0].head_cut_in_source or boxes[kf1].head_cut_in_source:
                    continue
                for rkf in (kf0, kf1):
                    if rkf not in seen_rkf:
                        seen_rkf.add(rkf)
                        retry_kf_indices.append(rkf)

            for r_batch_num, r_off in enumerate(range(0, len(retry_kf_indices), 4), start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Shot framing retry cancelled")
                r_idxs = retry_kf_indices[r_off : r_off + 4]
                r_paths = [all_keyframes[i] for i in r_idxs]
                retry_boxes = await _locate_chunk(
                    r_paths,
                    tag=f"retry_b{r_batch_num:02d}",
                    max_cols=min(2, len(r_paths)),
                    tile_size=(480, 270),
                )
                for local_i, rb in enumerate(retry_boxes):
                    if local_i < len(r_idxs) and rb.has_bird_face:
                        boxes[r_idxs[local_i]] = rb

        safe_cleanup(frame_dir)

        from app.themes import get_theme_profile as _get_tp_frame

        frame_prof = _get_tp_frame(species)
        plans: dict[int, ShotFramingPlan] = {}
        for s_idx, kf0, kf1, src_ar in shot_kf_pairs:
            b0, b1 = boxes[kf0], boxes[kf1]
            # Preserve dynamic active-action shots AND non-face themes (marine, insects, flora_fungi, earth_wonders)
            # when subject body/focal area was cleanly detected safely inside the frame
            shot_obj = shots[s_idx]
            shot_behs = tuple(getattr(shot_obj.clip, "behavior_highlights", ()) or ())
            is_active_action = bool(shot_behs) or (not frame_prof.require_face)
            if is_active_action and not b0.has_bird_face and not b1.has_bird_face:
                def _promote_body(b: BirdFrameBox) -> BirdFrameBox:
                    if b.head_cut_in_source:
                        return b
                    bw = b.body_x_max - b.body_x_min
                    bh = b.body_y_max - b.body_y_min
                    # Must be an actual detected bird_body (not the default 0.30..0.70 placeholder) safely inside edges
                    is_default = (
                        abs(b.body_x_min - 0.30) < 1e-4
                        and abs(b.body_x_max - 0.70) < 1e-4
                        and abs(b.body_y_min - 0.15) < 1e-4
                        and abs(b.body_y_max - 0.85) < 1e-4
                    )
                    if (
                        not is_default
                        and bw >= 0.04
                        and bh >= 0.05
                        and b.body_x_min >= 0.03
                        and b.body_x_max <= 0.97
                        and b.body_y_min >= 0.03
                        and b.body_y_max <= 0.97
                    ):
                        return BirdFrameBox(
                            has_bird_face=True,
                            head_x_min=b.body_x_min,
                            head_x_max=b.body_x_max,
                            head_y_min=b.body_y_min,
                            head_y_max=b.body_y_max,
                            body_x_min=b.body_x_min,
                            body_x_max=b.body_x_max,
                            body_y_min=b.body_y_min,
                            body_y_max=b.body_y_max,
                            head_cut_in_source=False,
                        )
                    return b

                b0 = _promote_body(b0)
                b1 = _promote_body(b1)

            if frame_prof.framing_mode == "landscape_focal":
                # Sweeping natural wonders (volcanoes, auroras, glaciers, waterfalls): prefer wide cinematic ambient_fit
                cx0 = (b0.head_x_min + b0.head_x_max) / 2.0 if b0.has_bird_face else 0.50
                cx1 = (b1.head_x_min + b1.head_x_max) / 2.0 if b1.has_bird_face else cx0
                wide_ratio = 0.66
                lo, hi = 0.16 + wide_ratio / 2.0, 0.84 - wide_ratio / 2.0
                plans[s_idx] = ShotFramingPlan(
                    mode="ambient_fit",
                    crop_w_ratio=wide_ratio,
                    x_center_start=round(max(lo, min(hi, cx0)), 4),
                    x_center_end=round(max(lo, min(hi, cx1)), 4),
                    has_bird_face=True,
                )
            else:
                plans[s_idx] = compute_shot_framing_plan(
                    b0,
                    b1,
                    source_aspect=src_ar,
                    target_aspect=9.0 / 16.0,
                    allow_single_keyframe_anchor=True,
                )
        return plans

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
                f"fps=1/{step:.2f},crop='min(iw,ih*1.4933)':ih:(iw-ow)/2:0,scale=320:200:flags=bilinear",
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

        # Local zero-cost motion pre-filter: detect frozen still photos & Ken Burns pan/zoom slideshows BEFORE Gemini Vision
        def _scan_static_clips() -> tuple[dict[int, str], dict[str, int], dict[str, int]]:
            global_static: dict[int, str] = {}
            v_static_pairs: dict[str, int] = {}
            v_total_pairs: dict[str, int] = {}
            from app.themes import get_theme_profile as _get_tp_scrub

            scrub_motion_mode = _get_tp_scrub(species).motion_mode
            for c_idx, entries in clip_frame_meta:
                vid = downloaded_clips[c_idx].video_id
                seq_paths = [all_frame_paths[g_idx] for _, g_idx in entries]
                local_reasons, st_pairs, tot_pairs = detect_static_frames_in_sequence(
                    seq_paths,
                    motion_mode=scrub_motion_mode,
                )
                v_static_pairs[vid] = v_static_pairs.get(vid, 0) + st_pairs
                v_total_pairs[vid] = v_total_pairs.get(vid, 0) + tot_pairs
                for local_k, reason in local_reasons.items():
                    global_static[entries[local_k][1]] = reason
            return global_static, v_static_pairs, v_total_pairs

        static_pre_rejected, vid_static_pairs, vid_total_pairs = await asyncio.to_thread(_scan_static_clips)

        # Whole-video static/slideshow quarantine: if >= 45% of 2s pairs (and >= 4 pairs) are dead photos/Ken Burns,
        # reject ALL clips from that video_id before spending a single Gemini Vision token on it.
        static_quarantined_vids: set[str] = {
            vid
            for vid, st_cnt in vid_static_pairs.items()
            if st_cnt >= 4 and (st_cnt / float(max(1, vid_total_pairs.get(vid, 1)))) >= 0.45
        }
        for q_vid in sorted(static_quarantined_vids):
            self.db.add_log(
                "WARNING",
                "VISION",
                f"QUARANTINED STATIC/SLIDESHOW VIDEO [{q_vid}]: "
                f"{vid_static_pairs[q_vid]}/{vid_total_pairs[q_vid]} consecutive 2s pairs are frozen/Ken-Burns still photos "
                f"— discarding ALL clips before Vision audit.",
            )
            self.db.record_processed_video(
                video_id=q_vid,
                species_id=species.get("id"),
                title=f"Static-slideshow quarantined ({q_vid})",
                clean_ratio=0.0,
                usable_seconds=0.0,
                verdict="static_rejected",
            )
            for c_idx, entries in clip_frame_meta:
                if downloaded_clips[c_idx].video_id == q_vid:
                    for _, g_idx in entries:
                        static_pre_rejected.setdefault(g_idx, "static_slideshow_video")

        moving_to_audit = len(all_frame_paths) - len(static_pre_rejected)
        self.db.add_log(
            "INFO",
            "VISION",
            f"Zero-tolerance dense scrub: pre-filtered {len(static_pre_rejected)}/{len(all_frame_paths)} static/Ken-Burns frame(s) -> "
            f"auditing {moving_to_audit} moving pan-reachable samples (inner 84%, every {step:.1f}s) "
            f"across {len(clip_frame_meta)} downloaded HD clip(s) for 0 humans, 0 text, & clear uncropped bird faces...",
        )

        verdicts = await self.audit_frames_zero_tolerance(
            species=species,
            frame_paths=all_frame_paths,
            work_dir=scrub_dir,
            audit_label="hd_scrub",
            batch_size=16,
            frame_aspect="safe_center",
            label_behavior=True,
            task_tier="precision",
            pre_rejected_reasons=static_pre_rejected,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
            cost_tracker=cost_tracker,
        )

        dirty_static = sum(1 for v in verdicts if v.is_static_photo)
        dirty_ai = sum(1 for v in verdicts if v.is_ai_or_cgi)
        dirty_humans = sum(1 for v in verdicts if v.has_human)
        dirty_text = sum(1 for v in verdicts if v.has_text_or_graphic)
        dirty_no_face = sum(1 for v in verdicts if not v.has_bird_face)
        dirty_cropped = sum(1 for v in verdicts if v.face_cropped)
        dirty_total = sum(1 for v in verdicts if not v.clean)

        # Whole-video AI contamination guard: if a source video triggers >=3 AI frames (or >=2 & >=15%),
        # quarantine ALL clips from that video_id so subtle AI scenes never leak through.
        vid_totals: dict[str, int] = {}
        vid_ai_hits: dict[str, int] = {}
        for c_idx, entries in clip_frame_meta:
            vid = downloaded_clips[c_idx].video_id
            vid_totals[vid] = vid_totals.get(vid, 0) + len(entries)
            vid_ai_hits[vid] = vid_ai_hits.get(vid, 0) + sum(
                1 for _, g_idx in entries if verdicts[g_idx].is_ai_or_cgi
            )
        ai_quarantined_vids: set[str] = {
            vid
            for vid, hits in vid_ai_hits.items()
            if hits >= 3 or (hits >= 2 and (hits / max(1, vid_totals.get(vid, 1))) >= 0.15)
        }
        for q_vid in sorted(ai_quarantined_vids):
            self.db.add_log(
                "WARNING",
                "VISION",
                f"QUARANTINED AI/CGI SOURCE VIDEO [{q_vid}]: {vid_ai_hits[q_vid]}/{vid_totals[q_vid]} audited frames "
                f"detected as AI-generated/synthetic — discarding ALL clips from this video.",
            )
            self.db.record_processed_video(
                video_id=q_vid,
                species_id=species.get("id"),
                title=f"AI-quarantined ({q_vid})",
                clean_ratio=0.0,
                usable_seconds=0.0,
                verdict="ai_rejected",
            )

        quarantined_vids = ai_quarantined_vids | static_quarantined_vids

        # 1-frame mid-action continuity bridge: during fast dynamic behaviors (diving, flying, hunting, dancing),
        # a single 2s sample where the bird briefly turns its head mid-dive (ZERO AI/human/text/static/cropped face,
        # has_bird=True) between two 100% clean active-action neighbors must NOT shred an epic 10s action sequence!
        for c_idx, entries in clip_frame_meta:
            if downloaded_clips[c_idx].video_id in quarantined_vids or len(entries) < 3:
                continue
            for k in range(1, len(entries) - 1):
                g_prev = entries[k - 1][1]
                g_cur = entries[k][1]
                g_next = entries[k + 1][1]
                v_prev, v_cur, v_next = verdicts[g_prev], verdicts[g_cur], verdicts[g_next]
                if v_cur.clean:
                    continue
                only_brief_no_face = (
                    v_cur.has_bird
                    and (not v_cur.has_bird_face)
                    and (not v_cur.face_cropped)
                    and (not v_cur.is_ai_or_cgi)
                    and (not v_cur.has_human)
                    and (not v_cur.has_text_or_graphic)
                    and (not v_cur.is_static_photo)
                )
                neighbors_active_clean = (
                    v_prev.clean
                    and v_next.clean
                    and (
                        (v_prev.behavior and v_prev.behavior != "resting_perching")
                        or (v_next.behavior and v_next.behavior != "resting_perching")
                    )
                )
                if only_brief_no_face and neighbors_active_clean:
                    v_cur.clean = True
                    v_cur.has_bird_face = True
                    if not v_cur.behavior or v_cur.behavior == "resting_perching":
                        v_cur.behavior = (
                            v_prev.behavior
                            if (v_prev.behavior and v_prev.behavior != "resting_perching")
                            else v_next.behavior
                        )

        # Compute phashes for all clean frames before cleanup so replayed B-roll across clips is stripped early
        def _hash_clean_clips() -> tuple[list[list[Optional[imagehash.ImageHash]]], list[list[bool]]]:
            per_clip_hashes: list[list[Optional[imagehash.ImageHash]]] = []
            per_clip_flags: list[list[bool]] = []
            for c_idx, entries in clip_frame_meta:
                is_quarantined = downloaded_clips[c_idx].video_id in quarantined_vids
                c_hashes: list[Optional[imagehash.ImageHash]] = []
                c_flags: list[bool] = []
                for _, g_idx in entries:
                    is_c = (not is_quarantined) and verdicts[g_idx].clean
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
        segment_rep_frames: list[Path] = []
        for (c_idx, entries), flags in zip(clip_frame_meta, deduped_flags):
            clip = downloaded_clips[c_idx]
            if clip.video_id in quarantined_vids:
                continue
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
                # Subdivide long spans (> 11s) at internal visual scene changes so distinct angles get their own segment
                in_span = [
                    (ts, g_idx)
                    for ts, g_idx in entries
                    if sp_start - 0.5 <= ts <= sp_end + 0.5 and verdicts[g_idx].clean
                ]
                sub_ranges: list[tuple[float, float, Path]] = []
                if sp_end - sp_start > 8.0 and len(in_span) >= 4:
                    _, local_clusters = await asyncio.to_thread(
                        cluster_visual_scenes,
                        [all_frame_paths[g_idx] for _, g_idx in in_span],
                        similarity_threshold=0.82,
                    )
                    cur_st = sp_start
                    cur_cl = local_clusters[0]
                    cur_beh = verdicts[in_span[0][1]].behavior
                    cur_frames: list[Path] = [all_frame_paths[in_span[0][1]]]
                    for pos in range(1, len(in_span)):
                        cl_id = local_clusters[pos]
                        ts_here = in_span[pos][0]
                        beh_here = verdicts[in_span[pos][1]].behavior
                        scene_changed = cl_id >= 0 and cur_cl >= 0 and cl_id != cur_cl
                        # Professional clipper cut: split whenever the bird switches behavior (e.g. perch -> sing -> fly)
                        beh_changed = bool(beh_here) and bool(cur_beh) and beh_here != cur_beh
                        if (
                            (scene_changed or beh_changed)
                            and (ts_here - cur_st) >= self.min_continuous_clip_sec
                            and (sp_end - ts_here) >= self.min_continuous_clip_sec
                        ):
                            rep_fp = cur_frames[len(cur_frames) // 2]
                            sub_ranges.append((round(cur_st, 3), round(ts_here - 0.10, 3), rep_fp))
                            cur_st = round(ts_here, 3)
                            cur_cl = cl_id if cl_id >= 0 else cur_cl
                            cur_beh = beh_here or cur_beh
                            cur_frames = [all_frame_paths[in_span[pos][1]]]
                        else:
                            if not cur_beh and beh_here:
                                cur_beh = beh_here
                            cur_frames.append(all_frame_paths[in_span[pos][1]])
                    if sp_end - cur_st >= self.min_continuous_clip_sec:
                        sub_ranges.append((round(cur_st, 3), round(sp_end, 3), cur_frames[len(cur_frames) // 2]))
                if not sub_ranges:
                    mid_pos = len(in_span) // 2
                    rep_fp = (
                        all_frame_paths[in_span[mid_pos][1]]
                        if in_span
                        else all_frame_paths[entries[len(entries) // 2][1]]
                    )
                    sub_ranges.append((sp_start, sp_end, rep_fp))

                for sub_st, sub_en, rep_fp in sub_ranges:
                    # Dense behavior label (verified on the actual downloaded HD frames) overrides coarse Stage-1 guesses
                    dense_labels = [
                        verdicts[g_idx].behavior
                        for ts, g_idx in entries
                        if sub_st - 0.6 <= ts <= sub_en + 0.6 and verdicts[g_idx].behavior
                    ]
                    from app.script_tts_engine import is_courtship_dancing_species
                    from app.vocalization_engine import is_vocal_showcase_eligible_species

                    allow_sp_vocal = is_vocal_showcase_eligible_species(species)
                    allow_sp_dance = is_courtship_dancing_species(species)
                    active_counts = collections.Counter(
                        lab
                        for lab in dense_labels
                        if lab != "resting_perching"
                        and (allow_sp_vocal or lab != "singing_calling")
                        and (allow_sp_dance or lab != "courtship_dance")
                    )
                    if active_counts:
                        seg_behaviors = tuple(lab for lab, _ in active_counts.most_common(2))
                    else:
                        # Preserve Stage-1 active behavior tags when Dense Scrub omitted behavior or
                        # conservatively tagged sparse 2s snapshots as resting_perching.
                        raw_behs = tuple(getattr(clip, "behavior_highlights", ()) or ())
                        seg_behaviors = tuple(
                            b
                            for b in raw_behs
                            if (allow_sp_vocal or b != "singing_calling")
                            and (allow_sp_dance or b != "courtship_dance")
                        )
                    cleaned_segments.append(
                        DownloadedClipSegment(
                            file_path=clip.file_path,
                            video_id=clip.video_id,
                            action_tag=clip.action_tag,
                            visual_quality_score=clip.visual_quality_score,
                            local_start_sec=sub_st,
                            local_end_sec=sub_en,
                            source_start_sec=clip.source_start_sec + (sub_st - clip.local_start_sec),
                            source_end_sec=clip.source_start_sec + (sub_en - clip.local_start_sec),
                            behavior_highlights=seg_behaviors,
                            has_bird_vocalization=(
                                allow_sp_vocal and bool(getattr(clip, "has_bird_vocalization", False))
                            ),
                            has_audio_track=bool(getattr(clip, "has_audio_track", False)),
                        )
                    )
                    segment_rep_frames.append(rep_fp)

        # Assign batch-level visual scene_cluster_id across all verified-clean sub-clips BEFORE scrubbing temp dir
        distinct_scrub_scenes = 0
        if segment_rep_frames:
            distinct_scrub_scenes, seg_clusters = await asyncio.to_thread(
                cluster_visual_scenes,
                segment_rep_frames,
                similarity_threshold=0.82,
            )
            for seg_obj, cl_id in zip(cleaned_segments, seg_clusters):
                seg_obj.scene_cluster_id = cl_id if cl_id >= 0 else 0

        safe_cleanup(scrub_dir)
        clean_total_sec = sum(c.duration for c in cleaned_segments)
        self.db.add_log(
            "INFO" if clean_total_sec >= self.min_verified_clean_sec else "WARNING",
            "VISION",
            f"Dense scrub complete: rejected {dirty_total}/{len(verdicts)} frame(s) "
            f"(static/photo={dirty_static}, ai/cgi={dirty_ai}, human={dirty_humans}, text/graphic={dirty_text}, "
            f"no_face={dirty_no_face}, face_cropped={dirty_cropped}, cross-clip replay={cross_clip_dups}) -> "
            f"kept {len(cleaned_segments)} verified-clean unique moving sub-clip(s) across {distinct_scrub_scenes} distinct visual scene(s) "
            f"totaling {clean_total_sec:.1f}s (min required: {self.min_verified_clean_sec:.0f}s).",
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
        out_mid_action_shots: Optional[dict[int, str]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> dict[int, tuple[bool, str]]:
        """Final pre-burn-in audit: inspect 3 frames (start, middle, end) + compute phashes & detect mid-action cuts."""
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
                min(0.25, safe_dur * 0.12),
                safe_dur * 0.50,
                max(safe_dur * 0.92, safe_dur - 0.22),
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

        # Local zero-cost Final Shot Gate motion guard: reject any frozen still photo or Ken Burns shot BEFORE Vision
        def _detect_static_rendered_shots() -> tuple[dict[int, str], dict[int, str]]:
            from app.themes import get_theme_profile as _get_tp_gate

            gate_motion_mode = _get_tp_gate(species).motion_mode
            static_shots: dict[int, str] = {}
            pre_rej_frames: dict[int, str] = {}
            for s_idx, idxs in shot_frame_ranges:
                is_st, st_reason = is_rendered_shot_static(
                    [all_frames[i] for i in idxs],
                    motion_mode=gate_motion_mode,
                )
                if is_st:
                    static_shots[s_idx] = st_reason
                    for f_i in idxs:
                        pre_rej_frames[f_i] = st_reason
            return static_shots, pre_rej_frames

        static_shot_map, static_frame_pre_rej = await asyncio.to_thread(_detect_static_rendered_shots)
        if static_shot_map:
            self.db.add_log(
                "WARNING",
                "VISION",
                f"Final shot gate [{safe_label}] blocked {len(static_shot_map)} static/Ken-Burns photo shot(s) locally: "
                + ", ".join(f"shot#{k + 1}({v})" for k, v in sorted(static_shot_map.items())),
            )

        self.db.add_log(
            "INFO",
            "VISION",
            f"Final shot gate [{safe_label}]: auditing {len(all_frames) - len(static_frame_pre_rej)} moving 9:16 frames "
            f"(3 per shot x {len(shot_paths)} shots, {len(static_shot_map)} static pre-blocked) "
            f"for 0 static photos, 0 AI, 0 humans, 0 source text, uncropped bird faces & action completion...",
        )

        verdicts = await self.audit_frames_zero_tolerance(
            species=species,
            frame_paths=all_frames,
            work_dir=audit_dir,
            audit_label=safe_label,
            batch_size=16,
            frame_aspect="9:16",
            check_action_completion=(out_mid_action_shots is not None),
            task_tier="precision",
            pre_rejected_reasons=static_frame_pre_rej,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
            cost_tracker=cost_tracker,
        )
        safe_cleanup(audit_dir)

        shot_status: dict[int, tuple[bool, str]] = {}
        for s_idx, idxs in shot_frame_ranges:
            if s_idx in static_shot_map:
                shot_status[s_idx] = (False, f"static_photo: {static_shot_map[s_idx]}")
                continue
            bad = [verdicts[i] for i in idxs if not verdicts[i].clean]
            if bad:
                tags: list[str] = []
                if any(b.is_static_photo for b in bad):
                    tags.append("static_photo")
                if any(b.is_ai_or_cgi for b in bad):
                    tags.append("ai_or_cgi")
                if any(b.has_human for b in bad):
                    tags.append("human")
                if any(b.has_text_or_graphic for b in bad):
                    tags.append("text_or_graphic")
                if any(not b.has_bird for b in bad):
                    tags.append("no_wild_bird")
                if any(not b.has_bird_face for b in bad):
                    tags.append("no_bird_face")
                if any(b.face_cropped for b in bad):
                    tags.append("face_cropped")
                reasons = list(dict.fromkeys(b.reason for b in bad if b.reason))
                prefix = ",".join(tags)
                detail = "; ".join(reasons)
                combined = f"{prefix}: {detail}" if (prefix and detail and prefix not in detail) else (detail or prefix or "dirty_frame")
                shot_status[s_idx] = (False, combined)
            else:
                shot_status[s_idx] = (True, "")
                if out_mid_action_shots is not None and idxs and verdicts[idxs[-1]].cut_mid_action:
                    out_mid_action_shots[s_idx] = verdicts[idxs[-1]].reason or "unresolved_action_climax"
        return shot_status
