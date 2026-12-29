"""Professional avian 'clipper director' brain: behavior coverage, targeted scouting and director-style cut planning.

Pure-Python / zero-API-cost helpers. A clip is any object exposing ``behavior_highlights`` (tuple[str]),
``duration`` (seconds) and optionally ``visual_quality_score`` / ``video_id``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable, Optional, Sequence

# Canonical wild-bird behaviors a professional clipper wants in one short film
ACTIVE_BEHAVIORS: tuple[str, ...] = (
    "singing_calling",
    "hunting_foraging",
    "flight_soaring",
    "nest_building",
    "nest_eggs",
    "feeding_chicks",
    "colony_flocking",
    "courtship_dance",
    "territorial_chase",
    "bathing_preening",
    "unique_behavior",
)
RESTING_LABEL = "resting_perching"

BEHAVIOR_TITLES_ID: dict[str, str] = {
    "singing_calling": "berkicau",
    "hunting_foraging": "mencari makan / berburu",
    "flight_soaring": "terbang",
    "nest_building": "membuat sarang",
    "nest_eggs": "mengerami telur",
    "feeding_chicks": "memberi makan anak/pasangan",
    "colony_flocking": "berkumpul dalam koloni",
    "courtship_dance": "menari / pamer",
    "territorial_chase": "mengusir lawan/mangsa",
    "bathing_preening": "mandi / merawat bulu",
    "unique_behavior": "perilaku unik",
}

# Zero-cost text -> behavior matcher (narration segment text drives which footage is shown)
BEHAVIOR_TEXT_PATTERNS: dict[str, re.Pattern[str]] = {
    "singing_calling": re.compile(r"\b(sing|sings|singing|song|songs|call|calls|calling|chirp\w*|warbl\w*|trill\w*|hoot\w*|melod\w*|vocal\w*|whistl\w*|cry|cries)\b", re.I),
    "hunting_foraging": re.compile(r"\b(hunt\w*|prey|catch\w*|dive[sd]?|diving|plunge\w*|forag\w*|fish\w*|insect\w*|nectar|seed\w*|snatch\w*|strike[sd]?|feast\w*|devour\w*|eats?|eating|food|meal|crack\w*|probe\w*|stalk\w*)\b", re.I),
    "flight_soaring": re.compile(r"\b(fly|flies|flying|flight|soar\w*|glid\w*|hover\w*|wings?|wingspan|airborne|takeoff|take off|swoop\w*|migrat\w*|sky|skies|aerial)\b", re.I),
    "nest_building": re.compile(r"\b(build\w*|weav\w*|twigs?|construct\w*|gather\w* (?:material|grass|mud)|mud|stitch\w*)\b", re.I),
    "nest_eggs": re.compile(r"\b(nests?|nesting|eggs?|incubat\w*|clutch|brood\w*|hatch\w*|cavity|burrow)\b", re.I),
    "feeding_chicks": re.compile(r"\b(chicks?|nestlings?|fledglings?|young|offspring|parents?|feeds? (?:its|her|his|their)|mate feeding|regurgitat\w*|raising|raise[sd]?)\b", re.I),
    "colony_flocking": re.compile(r"\b(colon\w*|flocks?|flocking|gather\w*|thousands|hundreds|together|swarm\w*|murmuration|crowd\w*|group\w*|rookery)\b", re.I),
    "courtship_dance": re.compile(r"\b(danc\w*|courtship|court\w*|mate|mates|mating|display\w*|bow\w*|plumage|fan\w*|show off|impress\w*|ritual|bower|partner|female)\b", re.I),
    "territorial_chase": re.compile(r"\b(chase[sd]?|chasing|territor\w*|defend\w*|drive[sd]? away|driving away|fight\w*|rival\w*|intrud\w*|mob\w*|aggress\w*|battle\w*|dispute\w*|expel\w*|steal\w*)\b", re.I),
    "bathing_preening": re.compile(r"\b(bath\w*|preen\w*|splash\w*|groom\w*|clean\w* (?:its|her|his)|dust\w*|shake\w*)\b", re.I),
    "unique_behavior": re.compile(r"\b(mimic\w*|tool|tools|camouflage\w*|unique|extraordinary|strange|remarkable|secret|trick\w*|clever|intelligen\w*)\b", re.I),
}

# What a professional film about each bird / wildlife / nature category should try to cover (ordered by priority)
CATEGORY_BEHAVIOR_PRIORITY: dict[str, tuple[str, ...]] = {
    # Birds
    "raptor": ("hunting_foraging", "flight_soaring", "feeding_chicks", "nest_eggs", "territorial_chase", "nest_building", "bathing_preening"),
    "seabird": ("colony_flocking", "hunting_foraging", "flight_soaring", "feeding_chicks", "nest_eggs", "courtship_dance", "territorial_chase", "nest_building"),
    "wader": ("hunting_foraging", "flight_soaring", "nest_building", "feeding_chicks", "courtship_dance", "territorial_chase", "colony_flocking"),
    "waterfowl": ("flight_soaring", "hunting_foraging", "courtship_dance", "feeding_chicks", "colony_flocking", "bathing_preening", "territorial_chase"),
    "songbird": ("singing_calling", "courtship_dance", "nest_building", "feeding_chicks", "hunting_foraging", "bathing_preening", "territorial_chase", "flight_soaring"),
    "parrot": ("colony_flocking", "feeding_chicks", "hunting_foraging", "flight_soaring", "nest_eggs", "singing_calling", "courtship_dance", "bathing_preening"),
    "exotic": ("courtship_dance", "singing_calling", "feeding_chicks", "hunting_foraging", "nest_building", "flight_soaring", "territorial_chase"),
    # Marine
    "cephalopod": ("unique_behavior", "hunting_foraging", "flight_soaring", "territorial_chase", "nest_eggs"),
    "reef_predator": ("hunting_foraging", "flight_soaring", "colony_flocking", "territorial_chase", "unique_behavior"),
    "sea_turtle_ray": ("flight_soaring", "hunting_foraging", "colony_flocking", "bathing_preening", "nest_eggs"),
    "marine_mammal": ("colony_flocking", "hunting_foraging", "singing_calling", "flight_soaring", "feeding_chicks"),
    "reef_fish": ("colony_flocking", "hunting_foraging", "unique_behavior", "territorial_chase", "bathing_preening"),
    "deep_jelly": ("flight_soaring", "unique_behavior", "colony_flocking", "hunting_foraging"),
    # Mammals
    "big_cat": ("hunting_foraging", "territorial_chase", "feeding_chicks", "bathing_preening", "unique_behavior"),
    "canid": ("colony_flocking", "hunting_foraging", "singing_calling", "feeding_chicks", "territorial_chase"),
    "primate": ("colony_flocking", "hunting_foraging", "feeding_chicks", "bathing_preening", "singing_calling", "unique_behavior"),
    "aquatic_mammal": ("hunting_foraging", "bathing_preening", "nest_building", "feeding_chicks", "colony_flocking"),
    "marsupial_exotic": ("hunting_foraging", "feeding_chicks", "colony_flocking", "territorial_chase", "unique_behavior"),
    "ungulate_bear": ("hunting_foraging", "colony_flocking", "territorial_chase", "feeding_chicks", "bathing_preening"),
    # Insects & Macro
    "mantis_predator": ("hunting_foraging", "unique_behavior", "flight_soaring", "territorial_chase"),
    "spider_arachnid": ("courtship_dance", "hunting_foraging", "nest_building", "unique_behavior"),
    "social_colony": ("colony_flocking", "nest_building", "hunting_foraging", "territorial_chase"),
    "beetle_armored": ("territorial_chase", "hunting_foraging", "flight_soaring", "unique_behavior"),
    "pollinator_butterfly": ("flight_soaring", "hunting_foraging", "colony_flocking", "unique_behavior"),
    "acoustic_insect": ("singing_calling", "unique_behavior", "flight_soaring", "hunting_foraging"),
    # Reptiles & Amphibians
    "lizard_chameleon": ("hunting_foraging", "unique_behavior", "territorial_chase", "bathing_preening"),
    "frog_amphibian": ("singing_calling", "hunting_foraging", "nest_eggs", "unique_behavior"),
    "salamander_newt": ("hunting_foraging", "unique_behavior", "nest_eggs", "bathing_preening"),
    "snake_serpent": ("hunting_foraging", "unique_behavior", "territorial_chase", "flight_soaring"),
    "crocodilian_turtle": ("hunting_foraging", "bathing_preening", "nest_eggs", "territorial_chase"),
    # Flora & Fungi
    "carnivorous_plant": ("hunting_foraging", "unique_behavior"),
    "moving_explosive_plant": ("unique_behavior", "hunting_foraging"),
    "giant_rare_bloom": ("unique_behavior", "colony_flocking"),
    "bioluminescent_fungi": ("unique_behavior", "colony_flocking"),
    "spore_parasitic_fungi": ("unique_behavior", "hunting_foraging"),
    # Earth Wonders
    "volcano_lava": ("unique_behavior", "territorial_chase"),
    "aurora_sky": ("unique_behavior", "flight_soaring"),
    "ice_glacier": ("unique_behavior", "territorial_chase"),
    "ocean_water_wonder": ("unique_behavior", "flight_soaring"),
    "geothermal_cave": ("unique_behavior", "singing_calling"),
}
DEFAULT_BEHAVIOR_PRIORITY: tuple[str, ...] = (
    "hunting_foraging", "flight_soaring", "singing_calling", "nest_building", "feeding_chicks",
    "courtship_dance", "colony_flocking", "territorial_chase", "bathing_preening",
)

# Concise species-anchored YouTube search phrasing (short 2-word phrases prevent YouTube from dropping the bird name!)
BEHAVIOR_QUERY_PHRASES: dict[str, str] = {
    "singing_calling": "singing call",
    "hunting_foraging": "foraging feeding",
    "flight_soaring": "flying 4k",
    "nest_building": "building nest",
    "nest_eggs": "nesting eggs",
    "feeding_chicks": "feeding chicks",
    "colony_flocking": "flock colony",
    "courtship_dance": "courtship display",
    "territorial_chase": "chasing territorial",
    "bathing_preening": "bathing preening",
    "unique_behavior": "wild behavior",
}


def _clip_behaviors(clip: Any) -> tuple[str, ...]:
    return tuple(b for b in (getattr(clip, "behavior_highlights", ()) or ()) if b)


def primary_behavior(clip: Any) -> str:
    """First (most prominent) active behavior of a clip, or '' for idle perching."""
    behaviors = _clip_behaviors(clip)
    return behaviors[0] if behaviors else ""


def infer_behaviors_from_text(text: str, *, limit: int = 3) -> tuple[str, ...]:
    """Infer which behaviors a narration line talks about (ranked by number of keyword hits)."""
    if not text:
        return ()
    scored: list[tuple[int, int, str]] = []
    for order, key in enumerate(ACTIVE_BEHAVIORS):
        hits = len(BEHAVIOR_TEXT_PATTERNS[key].findall(text))
        if hits:
            scored.append((-hits, order, key))
    scored.sort()
    return tuple(k for _, _, k in scored[: max(1, int(limit))])


def summarize_behavior_coverage(clips: Iterable[Any]) -> dict[str, float]:
    """Seconds of verified-clean footage available for each active behavior (a clip counts for all its tags)."""
    coverage: dict[str, float] = {}
    for clip in clips:
        dur = float(getattr(clip, "duration", 0.0) or 0.0)
        for beh in _clip_behaviors(clip):
            if beh in ACTIVE_BEHAVIORS:
                coverage[beh] = round(coverage.get(beh, 0.0) + dur, 2)
    return coverage


def count_distinct_behaviors(coverage: dict[str, float], *, min_sec: float = 3.5) -> int:
    return sum(1 for sec in coverage.values() if sec >= min_sec)


def behavior_priority_for_species(species: dict[str, Any]) -> tuple[str, ...]:
    cat = str(species.get("category") or "").strip().lower()
    return CATEGORY_BEHAVIOR_PRIORITY.get(cat, DEFAULT_BEHAVIOR_PRIORITY)


def missing_behaviors(
    species: dict[str, Any],
    coverage: dict[str, float],
    *,
    min_sec: float = 3.5,
    limit: int = 4,
) -> list[str]:
    """Most valuable behaviors for this bird category that the footage pool still lacks."""
    out = [b for b in behavior_priority_for_species(species) if coverage.get(b, 0.0) < min_sec]
    return out[: max(0, int(limit))]


def build_behavior_queries(
    species: dict[str, Any],
    missing: Sequence[str],
    *,
    limit: int = 3,
) -> list[str]:
    """Targeted YouTube queries aimed at footage of the behaviors/dynamics the pool is missing."""
    from app.themes import (
        THEME_BIRDS,
        THEME_EARTH_WONDERS,
        THEME_FLORA_FUNGI,
        THEME_INSECTS,
        THEME_MAMMALS,
        THEME_MARINE,
        THEME_REPTILES,
        resolve_theme_id,
    )

    common = str(species.get("common_name") or "").strip()
    if not common:
        return []
    theme = resolve_theme_id(species)
    if theme == THEME_BIRDS:
        phrases = BEHAVIOR_QUERY_PHRASES
        suffix = "wild"
    elif theme == THEME_MARINE:
        phrases = {
            "hunting_foraging": "hunting feeding underwater",
            "flight_soaring": "swimming gliding underwater 4k",
            "colony_flocking": "school pod ocean",
            "unique_behavior": "camouflage behavior underwater",
            "territorial_chase": "defense chase reef",
            "singing_calling": "whale song underwater",
            "feeding_chicks": "mother calf ocean",
            "nest_eggs": "nesting eggs reef",
            "bathing_preening": "cleaning station reef",
        }
        suffix = "4k"
    elif theme == THEME_MAMMALS:
        phrases = {
            "hunting_foraging": "hunting foraging",
            "colony_flocking": "pack herd family",
            "feeding_chicks": "mother cubs babies",
            "singing_calling": "howl roar call",
            "territorial_chase": "fight chase territory",
            "bathing_preening": "grooming swimming",
            "nest_building": "building den dam",
            "unique_behavior": "wildlife behavior 4k",
        }
        suffix = "wild"
    elif theme == THEME_INSECTS:
        phrases = {
            "hunting_foraging": "hunting catching prey macro",
            "unique_behavior": "macro timelapse behavior",
            "flight_soaring": "slow motion flying macro",
            "colony_flocking": "colony workers macro",
            "nest_building": "building nest web macro",
            "courtship_dance": "courtship display macro",
            "territorial_chase": "fight rivalry macro",
            "singing_calling": "calling sound macro",
        }
        suffix = "4k"
    elif theme == THEME_REPTILES:
        phrases = {
            "hunting_foraging": "hunting striking prey",
            "unique_behavior": "camouflage shedding wild",
            "singing_calling": "calling chorus night",
            "territorial_chase": "defense display wild",
            "nest_eggs": "nesting eggs wild",
            "bathing_preening": "swimming basking wild",
            "flight_soaring": "gliding jumping wild",
        }
        suffix = "4k"
    elif theme == THEME_FLORA_FUNGI:
        phrases = {
            "hunting_foraging": "catching trapping insect timelapse",
            "unique_behavior": "blooming growing time lapse",
            "colony_flocking": "forest spores glowing time lapse",
        }
        suffix = "4k"
    elif theme == THEME_EARTH_WONDERS:
        phrases = {
            "unique_behavior": "real footage nature documentary",
            "territorial_chase": "eruption calving action real",
            "flight_soaring": "time lapse dramatic sky water",
            "singing_calling": "real natural sound no music",
        }
        suffix = "4k"
    else:
        phrases = BEHAVIOR_QUERY_PHRASES
        suffix = "wild"

    queries: list[str] = []
    for beh in missing:
        phrase = phrases.get(beh)
        if not phrase:
            continue
        q = f"{common} {phrase} {suffix}".strip()
        if q not in queries:
            queries.append(q)
        if len(queries) >= max(0, int(limit)):
            break
    return queries


def balance_clips_by_behavior(
    clips: Sequence[Any],
    max_total_sec: float,
    *,
    max_share: float = 0.34,
) -> list[Any]:
    """Pick clips so every detected behavior is represented first, no behavior (or idle perching) dominates.

    Returns a sub-list (same objects) of ``clips`` whose total duration is ~max_total_sec.
    """
    pool = [c for c in clips if float(getattr(c, "duration", 0.0) or 0.0) > 0.0]
    if not pool:
        return []
    cap_each = max(8.0, float(max_total_sec) * max(0.15, min(0.9, float(max_share))))
    picked: list[Any] = []
    used_sec: dict[str, float] = {}
    total = 0.0

    def _key(c: Any) -> str:
        return primary_behavior(c) or "_idle"

    def _quality(c: Any) -> float:
        return float(getattr(c, "visual_quality_score", 5.0) or 5.0)

    remaining = sorted(pool, key=lambda c: (-_quality(c), -float(getattr(c, "duration", 0.0))))

    # Pass 1: best clip of every distinct active behavior (guaranteed coverage)
    for beh in ACTIVE_BEHAVIORS:
        for c in remaining:
            if c in picked:
                continue
            if beh in _clip_behaviors(c):
                picked.append(c)
                used_sec[_key(c)] = used_sec.get(_key(c), 0.0) + float(c.duration)
                total += float(c.duration)
                break

    # Pass 2: fill round-robin by least-represented behavior bucket until budget / per-behavior cap reached
    while total < max_total_sec:
        candidates = [
            c for c in remaining
            if c not in picked and used_sec.get(_key(c), 0.0) + float(c.duration) <= cap_each + 6.0
        ]
        if not candidates:
            break
        best = min(
            candidates,
            key=lambda c: (
                1 if _key(c) == "_idle" else 0,
                used_sec.get(_key(c), 0.0),
                -_quality(c),
            ),
        )
        picked.append(best)
        used_sec[_key(best)] = used_sec.get(_key(best), 0.0) + float(best.duration)
        total += float(best.duration)
    return picked


def director_report(shots: Sequence[Any]) -> dict[str, Any]:
    """Summarize behavior composition of the final cut (for metadata / logs)."""
    seq: list[str] = []
    sec: dict[str, float] = {}
    for shot in shots:
        clip = getattr(shot, "clip", shot)
        beh = primary_behavior(clip) or RESTING_LABEL
        dur = float(getattr(shot, "duration", 0.0) or 0.0)
        seq.append(beh)
        sec[beh] = round(sec.get(beh, 0.0) + dur, 2)
    active = {k: v for k, v in sec.items() if k != RESTING_LABEL}
    total = sum(sec.values()) or 1.0
    return {
        "behavior_sequence": seq,
        "behavior_seconds": sec,
        "distinct_active_behaviors": len(active),
        "active_behavior_share": round(sum(active.values()) / total, 3),
        "behaviors_shown": sorted(active, key=lambda k: -active[k]),
    }


def format_coverage_line(coverage: dict[str, float]) -> str:
    if not coverage:
        return "tidak ada perilaku aktif terdeteksi"
    parts = [
        f"{BEHAVIOR_TITLES_ID.get(k, k)}={v:.0f}s"
        for k, v in sorted(coverage.items(), key=lambda kv: -kv[1])
    ]
    return ", ".join(parts)


def dominant_behavior(labels: Sequence[str]) -> Optional[str]:
    """Most frequent active label among dense per-frame behavior verdicts (None if only resting/empty)."""
    active = [l for l in labels if l and l != RESTING_LABEL and l in ACTIVE_BEHAVIORS]
    if not active:
        return None
    return Counter(active).most_common(1)[0][0]
