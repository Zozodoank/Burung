"""6-segment documentary scriptwriter (Script Pool) + 1-Call Gemini TTS & Local Kokoro/Edge Fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Any, Callable, Optional

import httpx
import numpy as np
import soundfile as sf
from google import genai
from google.genai import types

from app import MODELS_DIR, resolve_binary_or_name, run_tracked_subprocess, safe_cleanup
from app.aivene_client import call_aivene_json_sync, extract_json_payload
from app.cost_tracker import JobCostTracker
from app.db import DatabaseManager
from app.quota_guard import (
    AiveneFallbackRequired,
    FALLBACK_AUTO_LOCAL,
    FALLBACK_LOCAL_ONLY,
    GlobalAutoStopError,
    QuotaGuard,
    TTSLocalFallbackRequired,
)
from app.vision_judge import ACTION_TAGS

DEFAULT_KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
)
DEFAULT_KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

GEMINI_TTS_STYLE_INSTRUCTION = (
    "Calm, warm, resonant wildlife documentary narrator. "
    "Unhurried storytelling pace around 118 words per minute with clear articulation "
    "and distinct natural pauses between paragraphs."
)

# 8 distinct opening hook archetypes so every video starts with fresh, unpredictable energy
HOOK_ARCHETYPES: tuple[tuple[str, str], ...] = (
    (
        "shocking_stat",
        "Open with a jaw-dropping real biological measurement or physical extreme (force, speed, wingspan, or sensory reach) that stops scrolling immediately.",
    ),
    (
        "mystery_question",
        "Open with a vivid, curiosity-triggering question about a strange behavior or hidden trait of this bird that viewers want answered.",
    ),
    (
        "myth_buster",
        "Open by flipping a common assumption people have about birds or this species, contrasting expectations with wild reality.",
    ),
    (
        "sensory_immersion",
        "Drop the viewer immediately into a tense, atmospheric sound-and-sight moment inside the bird's wild habitat before naming the species.",
    ),
    (
        "rare_secret",
        "Reveal a little-known survival secret or covert adaptation that almost nobody notices until they look closely.",
    ),
    (
        "dramatic_contrast",
        "Juxtapose a seemingly delicate or deceptive appearance against an extraordinary, formidable capability in the wild.",
    ),
    (
        "ancient_lineage",
        "Frame the bird as a living evolutionary relic or prehistoric marvel thriving quietly in today's wilderness.",
    ),
    (
        "high_stakes_moment",
        "Open right in the middle of a decisive split-second survival, hunting, flight, or wild instinct moment visible on screen.",
    ),
)

# 6 rotating educational storytelling lenses so narration feels fresh, flexible & genuinely informative (never a stiff template)
STORY_ANGLES: tuple[tuple[str, str], ...] = (
    (
        "biomechanics_adaptation",
        "Explain the natural engineering behind what viewers see — how beak shape, wing geometry, eyesight, talons, or feathers solve real physics challenges.",
    ),
    (
        "ecological_role",
        "Teach why this bird's daily actions matter to its ecosystem — balancing prey, dispersing seeds, shaping habitats, and surviving seasonal pressures.",
    ),
    (
        "hidden_intelligence",
        "Highlight surprising wild intelligence, sensory awareness, memory, social coordination, or clever problem-solving reflected in the footage.",
    ),
    (
        "evolutionary_edge",
        "Reveal why evolution sculpted this species' distinct colors, structure, and instincts to thrive where other birds struggle.",
    ),
    (
        "field_observer_flow",
        "Narrate like a passionate field biologist watching live — warm, conversational, curious, weaving concrete biological facts seamlessly across the scenes.",
    ),
    (
        "survival_physics",
        "Break down a fascinating real-world challenge (energy budget, water refraction, wind currents, predators, or scarce food) and how this bird beats it.",
    ),
)

_DANCE_WORD_RE = re.compile(r"\b(?:courtship\s+|mating\s+)?danc(?:e|es|ed|ing)\b", re.IGNORECASE)

# Only wild bird families/species that genuinely perform real courtship dances in nature.
# Parrots, kingfishers, raptors, ducks, geese, swans, storks, herons, pelicans, songbirds like robins/tits/goldfinches/nightingales
# do NOT perform courtship dances — 'dance' is strictly forbidden for non-dancing species!
_COURTSHIP_DANCING_NAME_RE = re.compile(
    r"\b(?:"
    r"bird[- ]of[- ]paradise|birds[- ]of[- ]paradise|riflebird|parotia|sicklebill|astrapia|manucode|"
    r"manakin|bowerbird|lyrebird|cock[- ]of[- ]the[- ]rock|umbrellabird|"
    r"crane|grebe|boob(?:y|ies)|albatross(?:es)?|flamingo|"
    r"widowbird|whydah|kagu|woodcock"
    r")\b",
    re.IGNORECASE,
)

_COURTSHIP_DANCING_GENUS_RE = re.compile(
    r"\b(?:"
    # Birds-of-Paradise (Paradisaeidae)
    r"paradisaea|diphyllodes|lophorina|pteridophora|parotia|cicinnurus|ptiloris|seleucidis|astrapia|epimachus|semioptera|"
    # Manakins (Pipridae), Bowerbirds (Ptilonorhynchidae), Lyrebirds (Menuridae), Cotingidae lek dancers
    r"ceratopipra|pipra|chiroxiphia|manacus|machaeropterus|"
    r"ptilonorhynchus|amblyornis|sericulus|chlamydera|"
    r"menura|rupicola|cephalopterus|"
    # Cranes (Gruidae), Grebes (Podicipedidae), Boobies (Sulidae), Albatrosses (Diomedeidae), Flamingos (Phoenicopteridae)
    r"grus|balearica|antigone|anthropoides|leucogeranus|"
    r"podiceps|aechmophorus|sula|diomedea|thalassarche|phoebastria|phoebetria|"
    r"phoenicopterus|phoeniconaias|phoenicoparrus|"
    # Widowbirds, Whydahs, Kagu, Ruff, Woodcock
    r"euplectes|vidua|rhynochetos|scolopax|calidris\s+pugnax"
    r")\b",
    re.IGNORECASE,
)


_NON_BIRD_DANCING_RE = re.compile(
    r"\b(peacock\s+jumping\s+spider|peacock\s+spider|maratus|dancing\s+telegraph\s+plant|codariocalyx)\b",
    re.IGNORECASE,
)


def is_courtship_dancing_species(species: Optional[dict[str, Any]]) -> bool:
    """Return True ONLY for species that biologically perform real courtship/rhythmic dances."""
    if not isinstance(species, dict):
        return False
    from app.themes import THEME_BIRDS, resolve_theme_id

    common = str(species.get("common_name") or "").strip()
    sci = str(species.get("scientific_name") or "").strip()
    if resolve_theme_id(species) != THEME_BIRDS:
        return bool(_NON_BIRD_DANCING_RE.search(f"{common} {sci}"))
    if common and _COURTSHIP_DANCING_NAME_RE.search(common):
        return True
    if sci and _COURTSHIP_DANCING_GENUS_RE.search(sci):
        return True
    return False


def detect_unseen_dance_leak(
    texts: Sequence[str],
    available_behaviors: Sequence[str],
    species: Optional[dict[str, Any]] = None,
) -> bool:
    """Return True if script mentions 'dance/dancing' for a non-dancing species OR when no dancing is in the footage."""
    combined = " ".join(str(t or "") for t in texts)
    if not _DANCE_WORD_RE.search(combined):
        return False
    # Hard ornithological rule: non-dancing birds NEVER get 'dance' in narration, even if Vision mislabeled a clip!
    if species is not None and not is_courtship_dancing_species(species):
        return True
    avail_set = {str(b).strip().lower() for b in (available_behaviors or ()) if str(b).strip()}
    if "courtship_dance" in avail_set:
        return False
    # For genuine dancing species with empty available_behaviors (generic mode), allow; otherwise require visual match
    if species is not None and is_courtship_dancing_species(species) and not avail_set:
        return False
    return True

# 6 rotating Like & Subscribe CTA angles so closing calls-to-action feel organic, never repetitive
CTA_ANGLES: tuple[tuple[str, str], ...] = (
    (
        "wonder_invite",
        "Invite viewers to tap like if this bird's wild ability amazed them, and subscribe to discover the next untamed species.",
    ),
    (
        "expedition_join",
        "Invite viewers to hit like and subscribe to join our wildlife journey into the world's rarest avian habitats.",
    ),
    (
        "curiosity_tease",
        "Ask viewers to leave a like for this remarkable survivor and subscribe so they never miss the next wild creature we uncover.",
    ),
    (
        "conservation_heart",
        "Encourage viewers to tap like to celebrate wild nature and subscribe for more close-up encounters with extraordinary birds.",
    ),
    (
        "nature_marvel",
        "Invite viewers to hit like if nature still surprises them, and subscribe for daily BBC-style wild bird stories.",
    ),
    (
        "rare_sighting",
        "Invite viewers to tap like for this rare glimpse into the wild and subscribe for the next unforgettable bird documentary.",
    ),
)


@dataclass
class ScriptSegment:
    action_tag: str
    text: str


@dataclass
class DocumentaryScript:
    title: str
    description: str
    hashtags: list[str]
    segments: list[ScriptSegment]
    script_model_used: str
    total_words: int
    hook_style: str = "sensory_immersion"
    video_hook: str = ""
    thumbnail_hook: str = ""
    cta_overlay: str = ""


@dataclass
class NarrationResult:
    raw_wav_path: Path
    master_wav_path: Path
    tts_engine_used: str
    duration_sec: float


def _clean_narration_text(text: str) -> str:
    """Strip accidental bracketed stage directions or markdown symbols before TTS."""
    cleaned = re.sub(r"\[[^\]]*\]", "", str(text or ""))
    cleaned = re.sub(r"\([^)]*pause[^)]*\)", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("*", "").replace("_", "").replace("#", "")
    return " ".join(cleaned.split()).strip()


def _sanitize_short_overlay(text: str, *, max_words: int = 7, max_chars: int = 48) -> str:
    """Clean and bound a short on-screen hook or CTA phrase."""
    cleaned = _clean_narration_text(text).strip(" \"'“”•|-—:;,.")
    if not cleaned:
        return ""
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:-—")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-—") or cleaned[:max_chars]
    return cleaned.strip()


def _build_fallback_thumbnail_hook(species: dict[str, Any], first_segment_text: str) -> str:
    """Derive a concise content-aware simple hook for the thumbnail if Gemini omits thumbnail_hook."""
    first_sentence = re.split(r"[.!?]", (first_segment_text or "").strip())[0].strip()
    words = [w for w in first_sentence.split() if w]
    if 3 <= len(words) <= 6:
        return _sanitize_short_overlay(" ".join(words), max_words=6, max_chars=42)
    cat = str(species.get("category") or "wild").strip().lower()
    cat_hooks = {
        "raptor": "Nature's Silent Apex Hunter",
        "owl": "Built for Silent Night Hunts",
        "poultry": "Wild Royalty of the Forest",
        "exotic": "Hidden Jewel of the Canopy",
        "waterfowl": "Master of Untamed Waters",
        "songbird": "Small Voice, Extraordinary Secret",
        "wader": "Patient Stalker of the Wetlands",
        "seabird": "Born to Rule the Open Ocean",
        "parrot": "Genius of the Wild Canopy",
        "flightless": "Earth's Living Prehistoric Giant",
    }
    return cat_hooks.get(cat, f"Inside the Wild World of {species.get('common_name', 'Wild Birds')}")


def _build_fallback_cta_overlay(species: dict[str, Any], cta_style: str) -> str:
    """Build a dynamic species-matched Like & Subscribe visual CTA badge fallback."""
    name = str(species.get("common_name") or "Wild Birds").strip()
    short_name = name if len(name) <= 20 else str(species.get("category") or "Wild Birds").title()
    templates = {
        "wonder_invite": f"LIKE FOR THE {short_name.upper()} · SUBSCRIBE",
        "expedition_join": "LIKE & SUBSCRIBE · NEXT WILD ENCOUNTER",
        "curiosity_tease": f"AMAZED BY {short_name.upper()}? LIKE & SUBSCRIBE",
        "conservation_heart": "CELEBRATE WILD NATURE · LIKE & SUBSCRIBE",
        "nature_marvel": "LIKE & SUBSCRIBE FOR MORE WILD BIRDS",
        "rare_sighting": f"RARE {short_name.upper()} SIGHTING · LIKE & SUBSCRIBE",
    }
    return templates.get(cta_style, "LIKE & SUBSCRIBE FOR MORE WILD BIRDS")


def _ensure_closing_has_cta(closing_text: str, species: dict[str, Any]) -> str:
    """Guarantee closing_shot spoken narration includes a natural Like & Subscribe CTA."""
    low = (closing_text or "").lower()
    if "like" in low and "subscribe" in low:
        return closing_text
    name = str(species.get("common_name") or "this remarkable bird").strip()
    fallback_cta = random.choice(
        (
            f"Tap like if the {name} amazed you, and subscribe to discover the next wild marvel.",
            f"Hit like to celebrate the {name}, and subscribe for more unforgettable wild bird stories.",
            "Leave a like if nature still surprises you, and subscribe for our next hidden wildlife encounter.",
        )
    )
    base = closing_text.rstrip()
    if base and base[-1] not in ".!?":
        base += "."
    return f"{base} {fallback_cta}".strip()


SCRIPT_MAX_OUTPUT_TOKENS = 2048
SCRIPT_THINKING_BUDGET = 0


def compute_script_word_budget(target_duration_sec: float = 80.0) -> tuple[int, int, int, int]:
    """Compute (min_words, max_words, min_seg_words, max_seg_words) calibrated to ~95-104 wpm documentary TTS pacing."""
    dur = max(45.0, min(90.0, float(target_duration_sec)))
    # Reserve ~3.3s for natural inter-segment breaths (5 x 0.50s) and 0.80s tail pause
    speech_sec = max(38.0, dur - 3.3)
    # Empirical Gemini BBC-style TTS rate is ~1.55-1.68 words/sec (~95-102 WPM); staying inside 1.52-1.70 prevents +20% overshoots
    min_words = max(70, int(round(speech_sec * 1.52)))
    max_words = max(min_words + 12, int(round(speech_sec * 1.70)))
    min_seg_words = max(10, (min_words // 6) - 2)
    max_seg_words = max(min_seg_words + 6, (max_words // 6) + 4)
    return min_words, max_words, min_seg_words, max_seg_words


def _extract_hashtags(description: str, extra_tags: Any = None) -> list[str]:
    tags: list[str] = []
    if isinstance(extra_tags, list):
        for t in extra_tags:
            val = str(t).strip()
            if val:
                tags.append(val if val.startswith("#") else f"#{val}")
    for found in re.findall(r"#[A-Za-z0-9_]+", description or ""):
        if found not in tags:
            tags.append(found)
    return tags[:8]


class ScriptTTSEngine:
    """Generates 6-segment BBC-style documentary scripts and normalized -14 LUFS master narration."""

    def __init__(self, db: DatabaseManager, quota_guard: QuotaGuard) -> None:
        self.db = db
        self.quota_guard = quota_guard
        self._kokoro_lock = threading.Lock()
        self._kokoro_instance: Any = None
        self._last_hook_style: Optional[str] = None
        self._last_cta_style: Optional[str] = None
        self._last_story_angle: Optional[str] = None

    def _pick_dynamic_styles(self) -> tuple[tuple[str, str], tuple[str, str]]:
        """Choose fresh hook & CTA archetypes that do not repeat the immediately preceding job."""
        hook_pool = [h for h in HOOK_ARCHETYPES if h[0] != self._last_hook_style] or list(HOOK_ARCHETYPES)
        cta_pool = [c for c in CTA_ANGLES if c[0] != self._last_cta_style] or list(CTA_ANGLES)
        chosen_hook = random.choice(hook_pool)
        chosen_cta = random.choice(cta_pool)
        self._last_hook_style = chosen_hook[0]
        self._last_cta_style = chosen_cta[0]
        return chosen_hook, chosen_cta

    def _pick_story_angle(self) -> tuple[str, str]:
        """Choose a fresh educational storytelling lens that does not repeat the previous job."""
        pool = [s for s in STORY_ANGLES if s[0] != self._last_story_angle] or list(STORY_ANGLES)
        chosen = random.choice(pool)
        self._last_story_angle = chosen[0]
        return chosen

    def _build_script_prompt(
        self,
        species: dict[str, Any],
        *,
        hook_archetype: tuple[str, str],
        cta_angle: tuple[str, str],
        target_duration_sec: float = 80.0,
        has_vocalization_showcase: bool = False,
        available_behaviors: Sequence[str] = (),
        story_angle: Optional[tuple[str, str]] = None,
        visual_scene_brief: str = "",
    ) -> str:
        from app.themes import THEME_BIRDS, THEME_EARTH_WONDERS, THEME_FLORA_FUNGI, get_theme_profile, resolve_theme_id

        theme_id = resolve_theme_id(species)
        theme_prof = get_theme_profile(theme_id)
        hook_name, hook_guide = hook_archetype
        cta_name, cta_guide = cta_angle
        angle_name, angle_guide = story_angle or STORY_ANGLES[0]
        dur = max(45.0, min(90.0, float(target_duration_sec)))
        min_words, max_words, min_seg_words, max_seg_words = compute_script_word_budget(dur)
        dur_low = max(42, int(round(dur - 4.0)))
        dur_high = min(90, int(round(dur + 4.0)))
        if has_vocalization_showcase:
            if theme_id == THEME_BIRDS:
                vocal_ending_note = (
                    f"- NATURAL BIRD-CALL SHOWCASE ENDING: Just before the final Like & Subscribe CTA sentence in beat 6, "
                    f"write a short evocative lead-in sentence inviting viewers to listen to the real wild call of {species['common_name']} "
                    f"(e.g., 'Now pause and listen closely to its unmistakable voice in the wild.'), followed by a period and then the separate final Like & Subscribe CTA sentence. "
                    f"(Our editor will insert pure natural bird song audio between those two sentences with zero voice-over!)\n"
                )
            else:
                sound_label = "real natural sound" if theme_id == THEME_EARTH_WONDERS else "real wild voice"
                vocal_ending_note = (
                    f"- NATURAL AUDIO SHOWCASE ENDING: Just before the final Like & Subscribe CTA sentence in beat 6, "
                    f"write a short evocative lead-in sentence inviting viewers to listen to the {sound_label} of {species['common_name']} "
                    f"(e.g., 'Now pause and listen closely to its raw sound in nature.'), followed by a period and then the separate final Like & Subscribe CTA sentence. "
                    f"(Our editor will insert pure natural audio between those two sentences with zero voice-over!)\n"
                )
        else:
            vocal_ending_note = ""
        behavior_plain = {
            "singing_calling": ("singing / calling", "sings, calls"),
            "hunting_foraging": ("hunting / foraging for food", "hunts, dives, probes, forages"),
            "flight_soaring": ("flying / soaring", "flies, hovers, glides, swoops"),
            "nest_building": ("building a nest", "weaves, gathers twigs, builds its nest"),
            "nest_eggs": ("incubating or guarding eggs at the nest", "incubates eggs, guards its nest"),
            "feeding_chicks": ("feeding chicks or a mate", "feeds its chicks, raises young"),
            "colony_flocking": ("gathering in a colony / flock", "gathers in flocks, coordinates in colonies"),
            "courtship_dance": ("courtship dance / display", "displays, performs a courtship dance"),
            "territorial_chase": ("chasing / driving away rivals or intruders", "chases rivals, defends territory"),
            "bathing_preening": ("bathing / preening feathers", "bathes, splashes, preens its feathers"),
            "unique_behavior": ("a remarkable wild survival behavior", "adapts, uses clever survival tactics"),
        }
        can_dance_species = is_courtship_dancing_species(species)
        norm_avail = [
            str(b).strip().lower()
            for b in (available_behaviors or ())
            if str(b).strip() in behavior_plain
            and (can_dance_species or str(b).strip().lower() != "courtship_dance")
        ]
        has_dance_visual = can_dance_species and ("courtship_dance" in norm_avail)
        shown_labels = [behavior_plain[b][0] for b in norm_avail]
        shown_verbs = ", ".join(behavior_plain[b][1] for b in norm_avail)

        if not can_dance_species:
            subject_word = "bird species" if theme_id == THEME_BIRDS else theme_prof.subject_noun
            dance_rule = (
                f"- STRICT SPECIES RULE: {species['common_name']} is NOT a courtship-dancing {subject_word}. "
                "NEVER use the words 'dance', 'dances', 'dancing', or 'courtship dance' anywhere in the narration! "
                "Only describe real behaviors or natural dynamics authentic to this subject and visible on screen.\n"
            )
        elif has_dance_visual:
            dance_rule = (
                f"- {species['common_name']} IS a genuine dancing bird species AND courtship display is visible in the footage, "
                "so you may naturally describe its real courtship dance in ONE beat.\n"
            )
        else:
            dance_rule = (
                "- STRICT VISUAL GROUNDING: Although this species can display in nature, there is NO dancing in this footage. "
                "Do NOT use the words 'dance', 'dances', 'dancing', or 'courtship dance' here — narrate the actual behaviors visible on screen.\n"
            )

        scene_context_line = (
            f"- Captured visual summary: {visual_scene_brief.strip()}\n"
            if (visual_scene_brief or "").strip()
            else ""
        )
        if shown_labels:
            footage_match_note = (
                f"VISUAL-GROUNDED FLEXIBLE STORYTELLING (our editor matches each visual cut to your narration):\n"
                f"{scene_context_line}"
                f"- Real wild behaviors ACTUALLY visible on screen: {'; '.join(shown_labels)}.\n"
                f"- Naturally weave these visible behaviors into different beats using crisp, authentic verbs ({shown_verbs}) "
                f"so what viewers hear matches what they see.\n"
                f"- For any remaining beats, DO NOT invent unseen behaviors — instead teach genuine, surprising educational facts "
                f"about {species['common_name']} (anatomy, biomechanics, vision/hearing, diet science, habitat ecology, flight physics, "
                f"nesting biology, or evolutionary role) that enrich what is on screen!\n"
                f"{dance_rule}\n"
            )
        else:
            footage_match_note = (
                f"VISUAL-GROUNDED FLEXIBLE STORYTELLING:\n"
                f"{scene_context_line}"
                f"- Anchor every beat in real, accurate biology, habitat ecology, anatomy, foraging strategy, flight, or wild survival facts "
                f"authentic to {species['common_name']}.\n"
                f"{dance_rule}\n"
            )

        hashtag_hint = " ".join(theme_prof.default_hashtags[:5])
        subject_label = "Species" if theme_id != THEME_EARTH_WONDERS else "Natural Phenomenon"
        science_domain = (
            "geology, physics, atmosphere, oceanography, or earth science"
            if theme_id == THEME_EARTH_WONDERS
            else (
                "botany, biomechanics, chemical defense, symbiosis, or mycology"
                if theme_id == THEME_FLORA_FUNGI
                else "anatomy, biomechanics, sensory biology, diet science, habitat ecology, or evolution"
            )
        )
        beat1_subject = "the bird's" if theme_id == THEME_BIRDS else f"{species['common_name']}'s"

        return (
            f"You are an engaging, sharp {theme_prof.narrator_persona} crafting a warm, "
            f"natural English voice-over for a 9:16 vertical mini-documentary.\n"
            f"{subject_label}: {species['common_name']} ({species['scientific_name']}, theme: {theme_prof.label_en}, category: {species['category']}).\n\n"
            f"EDUCATIONAL STORYTELLING LENS (angle: {angle_name}):\n"
            f"- {angle_guide}\n"
            f"- Write in a flexible, natural, conversational documentary flow — like ONE cohesive mini-story rather than "
            f"6 rigid textbook cards. Vary sentence length and transitions smoothly between beats.\n"
            f"- Teach viewers 3-4 genuinely memorable, scientifically accurate facts ({science_domain}).\n\n"
            f"DYNAMIC HOOK DIRECTION (style: {hook_name}):\n"
            f"- {hook_guide}\n"
            f"- Make Beat 1 instantly intriguing and specific to {species['common_name']} "
            f"(avoid generic openings like 'High above the canopy', 'Deep within', or 'Meet the...').\n\n"
            f"{footage_match_note}"
            f"FLEXIBLE 6-BEAT ARC (adapt topics freely to the actual footage — NEVER force rigid topics):\n"
            f"- Beat 1: Gripping opening hook anchored in {beat1_subject} most striking visible action or real natural trait.\n"
            f"- Beats 2-5: Flow freely across what viewers actually see + fascinating educational insights "
            f"({science_domain}, habitat context, real visible action). "
            f"Each beat should add a distinct angle with zero repetition.\n"
            f"- Beat 6: Memorable closing reflection + a warm, tailored Like & Subscribe CTA sentence.\n\n"
            f"STYLE & ANTI-CLICHÉ RULES:\n"
            f"- AVOID overused robotic AI clichés: 'surgical precision', 'deep within', 'eternal bond', 'lifelong bond', "
            f"'stunning plumage', 'breathtaking aerial mastery', 'masterpiece of nature', 'secret wonders', 'shimmering', "
            f"'a testament to', 'tapestry', 'symphony'. Use fresh, concrete, vivid everyday nature language instead.\n\n"
            f"DYNAMIC LIKE & SUBSCRIBE CTA DIRECTION (style: {cta_name}):\n"
            f"- {cta_guide}\n"
            f"- Make the final sentence of Beat 6 a clean, self-contained, warm Like & Subscribe CTA sentence "
            f"tailored specifically to {species['common_name']}.\n"
            f"{vocal_ending_note}\n"
            f"REQUIREMENTS:\n"
            f"- Language: English, crisp, warm, educational, scientifically accurate.\n"
            f"- Total word count across all 6 beats MUST be strictly between {min_words} and {max_words} words "
            f"(~{dur_low} to {dur_high} seconds spoken at 95-105 words per minute; DO NOT exceed {max_words} words so video scenes never repeat).\n"
            f"- Exactly 6 ordered beats (beat 1 to beat 6), each {min_seg_words} to {max_seg_words} words.\n"
            f"- Do NOT include stage directions, brackets, bullet markers, or speaker labels in beat text.\n"
            f"- Also provide these dynamic content-matched fields:\n"
            f"  * title: compelling, natural YouTube Shorts documentary title (under 65 chars, no clickbait all-caps)\n"
            f"  * thumbnail_hook: a simple, punchy 3 to 6 word curiosity hook placed below the thumbnail title, directly matching the key fact in this script (under 42 chars)\n"
            f"  * video_hook: a crisp 3 to 6 word on-screen opening hook banner for the first 3 seconds of the video (under 42 chars, matching Beat 1)\n"
            f"  * cta_overlay: a short, dynamic 4 to 7 word Like & Subscribe on-screen banner tailored to {species['common_name']} (under 46 chars, MUST include both 'Like' and 'Subscribe')\n"
            f"  * description: 2-3 vivid educational sentences + a short dynamic Like & Subscribe line + exactly 5 relevant hashtags (e.g. {hashtag_hint})\n\n"
            f"Return STRICT JSON with exact keys:\n"
            f'{{\n'
            f'  "title": "...",\n'
            f'  "thumbnail_hook": "...",\n'
            f'  "video_hook": "...",\n'
            f'  "cta_overlay": "...",\n'
            f'  "description": "...",\n'
            f'  "segments": [\n'
            f'    {{"beat": 1, "text": "..."}},\n'
            f'    {{"beat": 2, "text": "..."}},\n'
            f'    {{"beat": 3, "text": "..."}},\n'
            f'    {{"beat": 4, "text": "..."}},\n'
            f'    {{"beat": 5, "text": "..."}},\n'
            f'    {{"beat": 6, "text": "..."}}\n'
            f'  ]\n'
            f'}}'
        )

    async def generate_script(
        self,
        species: dict[str, Any],
        *,
        target_duration_sec: float = 80.0,
        has_vocalization_showcase: bool = False,
        available_behaviors: Sequence[str] = (),
        visual_scene_brief: str = "",
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> DocumentaryScript:
        """Generate a flexible, educational, visual-matched 6-beat script (Gemini Free Tier -> Aivene qwen3.7-flash)."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        has_aivene = self.quota_guard.is_aivene_fallback_available()
        if not has_gemini and not has_aivene:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        hook_archetype, cta_angle = self._pick_dynamic_styles()
        story_angle = self._pick_story_angle()
        prompt = self._build_script_prompt(
            species,
            hook_archetype=hook_archetype,
            cta_angle=cta_angle,
            target_duration_sec=target_duration_sec,
            has_vocalization_showcase=has_vocalization_showcase,
            available_behaviors=available_behaviors,
            story_angle=story_angle,
            visual_scene_brief=visual_scene_brief,
        )

        async def _invoke_script_llm(active_prompt: str, *, note_suffix: str = "") -> tuple[Any, Any, str]:
            out_payload: Any = None
            out_resp: Any = None
            out_model = ""
            if has_gemini:
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=55_000),
                )

                attempt_n = {"n": 0}

                def _call(model_id: str) -> tuple[dict[str, Any], Any]:
                    attempt_n["n"] += 1
                    eff_tokens = (
                        SCRIPT_MAX_OUTPUT_TOKENS
                        if attempt_n["n"] == 1
                        else max(SCRIPT_MAX_OUTPUT_TOKENS * 2, 4096)
                    )
                    cfg_kwargs: dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "temperature": 0.80,
                        "max_output_tokens": eff_tokens,
                        "thinking_config": types.ThinkingConfig(thinking_level="MINIMAL"),
                    }
                    try:
                        response = client.models.generate_content(
                            model=model_id,
                            contents=active_prompt,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                    except Exception as exc:
                        err_low = str(exc).lower()
                        err_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                        if (
                            err_code == 400
                            or "400" in err_low
                            or "invalid_argument" in err_low
                            or "invalid argument" in err_low
                            or "thinking" in err_low
                        ):
                            try:
                                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                                response = client.models.generate_content(
                                    model=model_id,
                                    contents=active_prompt,
                                    config=types.GenerateContentConfig(**cfg_kwargs),
                                )
                            except Exception:
                                cfg_kwargs.pop("thinking_config", None)
                                response = client.models.generate_content(
                                    model=model_id,
                                    contents=active_prompt,
                                    config=types.GenerateContentConfig(**cfg_kwargs),
                                )
                        else:
                            raise
                    raw_text = (response.text or "").strip()
                    if not raw_text:
                        raise ValueError("Empty JSON response from Gemini Scriptwriter")
                    return extract_json_payload(raw_text), response

                try:
                    (out_payload, out_resp), out_model = await self.quota_guard.execute_with_routing(
                        "script",
                        _call,
                        cancel_event=cancel_event,
                        on_cooldown_wait=on_cooldown_wait,
                    )
                except AiveneFallbackRequired:
                    out_payload = None

            if out_payload is None:
                cfg = self.quota_guard.aivene_config
                script_m = str(cfg.get("script_model") or "qwen3.7-flash").strip()
                backup_m = str(cfg.get("vision_precision_model") or "gemma-4-31b-it").strip()
                out_payload, out_resp, used_m = await asyncio.wait_for(
                    asyncio.to_thread(
                        call_aivene_json_sync,
                        model_id=script_m,
                        prompt=active_prompt,
                        temperature=0.80,
                        max_output_tokens=SCRIPT_MAX_OUTPUT_TOKENS,
                        base_url=str(cfg.get("base_url") or ""),
                        timeout_sec=60.0,
                        disable_reasoning=True,
                        fallback_models=(backup_m,),
                    ),
                    timeout=70.0,
                )
                self.quota_guard.record_aivene_call("script", used_m)
                out_model = f"aivene/{used_m}"

            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="script",
                    model_id=out_model,
                    response=out_resp,
                    note=f"hook={hook_archetype[0]}, angle={story_angle[0]}, cta={cta_angle[0]}{note_suffix}",
                )
            return out_payload, out_resp, out_model

        def _parse_segments(raw_payload: Any) -> list[ScriptSegment]:
            raw_segs = raw_payload.get("segments") or [] if isinstance(raw_payload, dict) else []
            by_tag: dict[str, str] = {}
            by_beat: dict[int, str] = {}
            ordered_texts: list[str] = []
            if isinstance(raw_segs, list):
                for seg in raw_segs:
                    if not isinstance(seg, dict):
                        continue
                    txt = _clean_narration_text(seg.get("text", ""))
                    if not txt:
                        continue
                    ordered_texts.append(txt)
                    tag = str(seg.get("action_tag", "")).strip().lower()
                    if tag in ACTION_TAGS and tag not in by_tag:
                        by_tag[tag] = txt
                    beat_raw = seg.get("beat")
                    if beat_raw is not None:
                        try:
                            b_num = int(beat_raw)
                            if 1 <= b_num <= len(ACTION_TAGS) and b_num not in by_beat:
                                by_beat[b_num] = txt
                        except (TypeError, ValueError):
                            pass

            parsed_segs: list[ScriptSegment] = []
            for idx, expected_tag in enumerate(ACTION_TAGS):
                text = by_beat.get(idx + 1) or by_tag.get(expected_tag)
                if not text and idx < len(ordered_texts):
                    text = ordered_texts[idx]
                if not text:
                    raise ValueError(
                        f"Scriptwriter returned fewer than 6 valid segments (missing beat {idx + 1} / '{expected_tag}')"
                    )
                if expected_tag == "closing_shot":
                    text = _ensure_closing_has_cta(text, species)
                parsed_segs.append(ScriptSegment(action_tag=expected_tag, text=text))
            return parsed_segs

        payload, _, model_used = await _invoke_script_llm(prompt)
        segments = _parse_segments(payload)
        did_dance_rewrite = False

        # Post-generation anti-hallucination guard: if LLM still slipped 'dance/dancing' for a non-dancing species
        # OR when courtship_dance is NOT in the captured visuals, auto-rewrite cleanly once so phantom dances never reach TTS!
        if detect_unseen_dance_leak([s.text for s in segments], available_behaviors, species=species):
            self.db.add_log(
                "WARNING",
                "SCRIPT",
                f"Detected invalid 'dance' mention in draft script for [{species['common_name']}] -> "
                f"rewriting cleanly to match species biology & actual visible footage...",
            )
            rewrite_prompt = (
                f"{prompt}\n\n"
                f"CRITICAL CORRECTION REQUIRED: Your previous draft used the word 'dance/dancing', which is NOT valid "
                f"for {species['common_name']} in this video! Rewrite the 6 beats with ZERO occurrences of 'dance', "
                f"'dances', 'dancing', or 'courtship dance'. Replace that beat with a genuinely fascinating, natural "
                f"educational fact about {species['common_name']} (its anatomy, diet, flight, senses, habitat, or actual visible behaviors)."
            )
            try:
                rewritten_payload, _, rw_model = await _invoke_script_llm(
                    rewrite_prompt, note_suffix="_nodance_rewrite"
                )
                rewritten_segs = _parse_segments(rewritten_payload)
                if not detect_unseen_dance_leak([s.text for s in rewritten_segs], available_behaviors, species=species):
                    payload = rewritten_payload
                    segments = rewritten_segs
                    model_used = rw_model
                    did_dance_rewrite = True
            except Exception:
                pass

        # Post-generation minimum word-count guard: prevent under-written ~50-68w LLM scripts (which synthesize to <32s via Kokoro)
        req_min_words, req_max_words, req_seg_min, req_seg_max = compute_script_word_budget(target_duration_sec)
        draft_words = sum(len(s.text.split()) for s in segments)
        min_acceptable_words = min(72, max(66, req_min_words - 8))
        if (
            not did_dance_rewrite
            and all(len(s.text.split()) >= 6 for s in segments[:5])
            and draft_words < min_acceptable_words
        ):
            self.db.add_log(
                "WARNING",
                "SCRIPT",
                f"Draft script for [{species['common_name']}] too short ({draft_words}w < {min_acceptable_words}w target {req_min_words}-{req_max_words}w) -> expanding cleanly...",
            )
            expand_prompt = (
                f"{prompt}\n\n"
                f"LENGTH CORRECTION REQUIRED: Your previous draft was only {draft_words} words total — below the required "
                f"{req_min_words} to {req_max_words} words! Expand each of the 6 beats to {req_seg_min}..{req_seg_max} rich, "
                f"engaging words (total strictly {req_min_words}..{req_max_words} words) with concrete educational facts."
            )
            try:
                exp_payload, _, exp_model = await _invoke_script_llm(
                    expand_prompt, note_suffix="_expand_words"
                )
                exp_segs = _parse_segments(exp_payload)
                exp_words = sum(len(s.text.split()) for s in exp_segs)
                if (
                    exp_words > draft_words
                    and exp_words <= max(145, req_max_words + 35)
                    and not detect_unseen_dance_leak([s.text for s in exp_segs], available_behaviors, species=species)
                ):
                    payload = exp_payload
                    segments = exp_segs
                    model_used = exp_model
            except Exception:
                pass

        title = str(payload.get("title") or f"The Secret Life of the {species['common_name']}").strip()
        description = str(payload.get("description") or "").strip()

        thumbnail_hook = _sanitize_short_overlay(
            str(payload.get("thumbnail_hook") or ""),
            max_words=6,
            max_chars=44,
        ) or _build_fallback_thumbnail_hook(species, segments[0].text)

        video_hook = _sanitize_short_overlay(
            str(payload.get("video_hook") or ""),
            max_words=6,
            max_chars=44,
        ) or thumbnail_hook

        cta_overlay = _sanitize_short_overlay(
            str(payload.get("cta_overlay") or ""),
            max_words=8,
            max_chars=48,
        )
        if not cta_overlay or ("like" not in cta_overlay.lower() or "subscribe" not in cta_overlay.lower()):
            cta_overlay = _build_fallback_cta_overlay(species, cta_angle[0])

        total_words = sum(len(s.text.split()) for s in segments)
        hashtags = _extract_hashtags(description, payload.get("hashtags"))
        if not hashtags:
            slug_tag = re.sub(r"[^A-Za-z0-9]", "", species["common_name"])
            hashtags = [
                f"#{slug_tag}" if slug_tag else "#WildBirds",
                "#WildlifeDocumentary",
                "#BirdLife",
                "#NatureShorts",
                "#Ornithology",
            ]
            if description:
                description = f"{description}\n\n{' '.join(hashtags)}"
            else:
                description = f"Discover the wild world of the {species['common_name']} ({species['scientific_name']}).\n\n{' '.join(hashtags)}"

        self.db.add_log(
            "INFO",
            "SCRIPT",
            f"Generated 6-beat educational script via {model_used} ({total_words}w, hook={hook_archetype[0]}, angle={story_angle[0]}, cta={cta_angle[0]}): "
            f"\"{title}\" | Thumb hook: \"{thumbnail_hook}\"",
        )

        return DocumentaryScript(
            title=title,
            description=description,
            hashtags=hashtags,
            segments=segments,
            script_model_used=model_used,
            total_words=total_words,
            hook_style=hook_archetype[0],
            video_hook=video_hook,
            thumbnail_hook=thumbnail_hook,
            cta_overlay=cta_overlay,
        )

    async def synthesize_master_narration(
        self,
        script: DocumentaryScript,
        job_dir: Path,
        *,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        cost_tracker: Optional[JobCostTracker] = None,
    ) -> NarrationResult:
        """Synthesize narration via Tier 1 Gemini 1-Call TTS -> Tier 2 Kokoro -> Tier 3 Edge-TTS -> -14 LUFS."""
        raw_wav = job_dir / "narration_raw.wav"
        master_wav = job_dir / "narration_master.wav"
        tts_engine_used: Optional[str] = None
        gemini_tts_response: Any = None

        # Tier 1: Gemini 1-Call TTS (skipped completely in 'local_only' mode -> 100% Kokoro local!)
        tts_mode = self.quota_guard.tts_fallback_mode
        if tts_mode == FALLBACK_LOCAL_ONLY:
            self.quota_guard.mark_local_tts_fallback_active(True)
            kokoro_v = str(self.quota_guard.tts_config.get("kokoro_voice", "af_sky"))
            self.db.add_log(
                "INFO",
                "TTS",
                f"TTS mode 'local_only' -> synthesizing directly via local Kokoro-82M (voice={kokoro_v}).",
            )
        else:
            should_try_gemini = not (
                tts_mode == FALLBACK_AUTO_LOCAL
                and self.quota_guard.is_tts_pool_exhausted()
            )
            if should_try_gemini:
                try:
                    tts_engine_used, gemini_tts_response = await self._synthesize_gemini_1call(
                        script=script,
                        output_wav=raw_wav,
                        cancel_event=cancel_event,
                        on_cooldown_wait=on_cooldown_wait,
                    )
                except GlobalAutoStopError:
                    raise
                except TTSLocalFallbackRequired as fb_exc:
                    self.db.add_log("WARNING", "TTS", str(fb_exc))
                except Exception as exc:
                    if tts_mode != FALLBACK_AUTO_LOCAL:
                        raise
                    self.db.add_log(
                        "WARNING",
                        "TTS",
                        f"Gemini 1-Call TTS failed ({str(exc)[:140]}); activating local TTS fallback.",
                    )
                    self.quota_guard.mark_local_tts_fallback_active(True)
            else:
                self.quota_guard.mark_local_tts_fallback_active(True)
                self.db.add_log(
                    "INFO",
                    "TTS",
                    "Gemini TTS pool already EXHAUSTED -> routing directly to local TTS fallback.",
                )

        # Tier 2 & Tier 3: Local Offline TTS (Kokoro-82M ONNX -> Edge-TTS)
        if tts_engine_used is None:
            if tts_mode not in (FALLBACK_AUTO_LOCAL, FALLBACK_LOCAL_ONLY):
                raise GlobalAutoStopError("AUTO-STOPPED: GEMINI TTS QUOTA EXHAUSTED")

            self.quota_guard.mark_local_tts_fallback_active(True)
            priority = list(
                self.quota_guard.tts_config.get("local_priority", ["kokoro", "edge_tts"])
            )
            errors: list[str] = []

            for engine in priority:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("TTS fallback cancelled")
                try:
                    if engine == "kokoro":
                        tts_engine_used = await self._synthesize_kokoro_local(
                            script=script,
                            output_wav=raw_wav,
                            cancel_event=cancel_event,
                        )
                        break
                    elif engine == "edge_tts":
                        tts_engine_used = await self._synthesize_edge_tts(
                            script=script,
                            output_wav=raw_wav,
                            job_dir=job_dir,
                            cancel_event=cancel_event,
                        )
                        break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    err_msg = f"{engine} failed: {str(exc)[:180]}"
                    errors.append(err_msg)
                    self.db.add_log("WARNING", "TTS", f"Local fallback {err_msg}")

            if tts_engine_used is None:
                raise RuntimeError(
                    f"All TTS engines failed (Gemini + local fallbacks): {' | '.join(errors)}"
                )

        # Normalize narration_raw.wav to -14 LUFS -> narration_master.wav
        await self._normalize_lufs(raw_wav, master_wav, cancel_event=cancel_event)
        duration_sec = await self._probe_audio_duration(master_wav, cancel_event=cancel_event)

        if cost_tracker is not None:
            if gemini_tts_response is not None:
                cost_tracker.record_response(
                    stage="tts",
                    model_id=tts_engine_used,
                    response=gemini_tts_response,
                    audio_duration_sec=duration_sec,
                    note=f"audio={duration_sec:.1f}s",
                )
            else:
                cost_tracker.record_local_free(stage="tts", engine=tts_engine_used)

        self.db.add_log(
            "INFO",
            "TTS",
            f"Master narration ready via [{tts_engine_used}]: {duration_sec:.2f}s normalized to -14 LUFS.",
        )
        return NarrationResult(
            raw_wav_path=raw_wav,
            master_wav_path=master_wav,
            tts_engine_used=tts_engine_used,
            duration_sec=duration_sec,
        )

    async def _synthesize_gemini_1call(
        self,
        *,
        script: DocumentaryScript,
        output_wav: Path,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[str, Any]:
        """Tier 1: Join all 6 segments into 1 single Gemini TTS request (6x RPD savings)."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        joined_narration = "\n\n".join(seg.text for seg in script.segments)
        tts_prompt = (
            f"# AUDIO PROFILE\n"
            f"Style: {GEMINI_TTS_STYLE_INSTRUCTION}\n\n"
            f"#### TRANSCRIPT\n"
            f"{joined_narration}"
        )
        voice_name = str(self.quota_guard.tts_config.get("gemini_voice", "Despina"))
        client_v1beta = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=90_000),
        )

        def _extract_audio_from_response(response: Any) -> Optional[tuple[bytes, str]]:
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline is not None and getattr(inline, "data", None):
                        raw = inline.data
                        if isinstance(raw, str):
                            raw = base64.b64decode(raw)
                        mime = str(getattr(inline, "mime_type", "audio/L16;rate=24000") or "")
                        return bytes(raw), mime
            return None

        def _call(model_id: str) -> tuple[bytes, str, Any]:
            gen_config = types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name
                        )
                    )
                ),
            )
            try:
                response = client_v1beta.models.generate_content(
                    model=model_id,
                    contents=tts_prompt,
                    config=gen_config,
                )
                extracted = _extract_audio_from_response(response)
                if extracted is not None:
                    return extracted[0], extracted[1], response
            except Exception as first_exc:
                err_txt = str(first_exc).lower()
                if "speechconfig" in err_txt and "cannot find field" in err_txt:
                    # Retry via v1alpha for preview/newer Gemini TTS models requiring v1alpha schema
                    client_v1alpha = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(api_version="v1alpha", timeout=90_000),
                    )
                    response = client_v1alpha.models.generate_content(
                        model=model_id,
                        contents=tts_prompt,
                        config=gen_config,
                    )
                    extracted = _extract_audio_from_response(response)
                    if extracted is not None:
                        return extracted[0], extracted[1], response
                raise
            raise ValueError("Gemini TTS response contained no inline audio bytes")

        (audio_bytes, mime_type, raw_response), model_used = await self.quota_guard.execute_with_routing(
            "tts",
            _call,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
        )

        self._write_gemini_audio_wav(audio_bytes, mime_type, output_wav)
        self.db.add_log(
            "INFO",
            "TTS",
            f"1-Call Gemini TTS succeeded via {model_used} (voice={voice_name}).",
        )
        return model_used, raw_response

    @staticmethod
    def _write_gemini_audio_wav(audio_bytes: bytes, mime_type: str, output_wav: Path) -> None:
        """Write Gemini TTS bytes to WAV whether returned as RIFF WAV or raw 24kHz PCM."""
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        if audio_bytes[:4] == b"RIFF":
            output_wav.write_bytes(audio_bytes)
            return

        rate_match = re.search(r"rate=(\d+)", mime_type, flags=re.IGNORECASE)
        sample_rate = int(rate_match.group(1)) if rate_match else 24000
        with wave.open(str(output_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit signed LE PCM
            wf.setframerate(sample_rate)
            wf.writeframes(audio_bytes)

    def _download_file_atomic(
        self,
        url: str,
        dest: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Download a model file atomically via resumable .part file into assets/models/."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_suffix(dest.suffix + ".part")
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=30.0)
        for attempt in range(1, 5):
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": "AvianAutoStudio/2.2 (Ubuntu Linux)"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"
            try:
                with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout) as resp:
                    if resp.status_code == 416 and existing_size > 0:
                        os.replace(part_path, dest)
                        return
                    resp.raise_for_status()
                    mode = "ab" if (existing_size > 0 and resp.status_code == 206) else "wb"
                    with part_path.open(mode) as out_fh:
                        for chunk in resp.iter_bytes(chunk_size=262144):
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("Model download cancelled")
                            if chunk:
                                out_fh.write(chunk)
                os.replace(part_path, dest)
                return
            except Exception:
                if cancel_event is not None and cancel_event.is_set():
                    safe_cleanup(part_path)
                    raise
                if attempt >= 4:
                    raise
                time.sleep(2.0 * attempt)

    def _ensure_kokoro_models(self, cancel_event: Optional[asyncio.Event] = None) -> tuple[Path, Path]:
        """Ensure Kokoro ONNX model (int8/fp32) and voices-v1.0.bin are cached in assets/models/."""
        tts_cfg = self.quota_guard.tts_config
        model_url = str(tts_cfg.get("kokoro_model_url") or DEFAULT_KOKORO_MODEL_URL)
        model_name = Path(model_url.split("?")[0]).name or "kokoro-v1.0.int8.onnx"
        model_path = MODELS_DIR / model_name
        # Reuse existing full fp32 or int8 model if already cached on disk
        if not model_path.exists() or model_path.stat().st_size < 1_000_000:
            for alt_name in ("kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx"):
                alt_path = MODELS_DIR / alt_name
                if alt_path.exists() and alt_path.stat().st_size >= 1_000_000:
                    model_path = alt_path
                    break

        voices_path = MODELS_DIR / "voices-v1.0.bin"

        if not model_path.exists() or model_path.stat().st_size < 1_000_000:
            self.db.add_log("INFO", "TTS", f"Downloading Kokoro-82M ONNX model to {model_path}...")
            self._download_file_atomic(model_url, model_path, cancel_event=cancel_event)

        if not voices_path.exists() or voices_path.stat().st_size < 100_000:
            url = str(tts_cfg.get("kokoro_voices_url") or DEFAULT_KOKORO_VOICES_URL)
            self.db.add_log("INFO", "TTS", f"Downloading Kokoro-82M voices bundle to {voices_path}...")
            self._download_file_atomic(url, voices_path, cancel_event=cancel_event)

        return model_path, voices_path

    def _get_kokoro_engine(self, cancel_event: Optional[asyncio.Event] = None) -> Any:
        with self._kokoro_lock:
            if self._kokoro_instance is not None:
                return self._kokoro_instance
            from kokoro_onnx import Kokoro

            model_path, voices_path = self._ensure_kokoro_models(cancel_event=cancel_event)
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                cpu_cnt = max(2, os.cpu_count() or 2)
                sess_opts.intra_op_num_threads = cpu_cnt
                sess_opts.inter_op_num_threads = 1
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.enable_cpu_mem_arena = True
                try:
                    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                except Exception:
                    pass
                providers = ["CPUExecutionProvider"]
                session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
                if not hasattr(session, "_model_path"):
                    setattr(session, "_model_path", str(model_path))
                self._kokoro_instance = Kokoro.from_session(session, str(voices_path))
            except Exception:
                self._kokoro_instance = Kokoro(str(model_path), str(voices_path))
            return self._kokoro_instance

    async def _synthesize_kokoro_local(
        self,
        *,
        script: DocumentaryScript,
        output_wav: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> str:
        """Tier 2: Offline Kokoro-82M ONNX synthesis with 0.50s inter-segment & 0.80s tail silence."""
        tts_cfg = self.quota_guard.tts_config
        voice = str(tts_cfg.get("kokoro_voice", "af_sky")).strip() or "af_sky"
        fallback_voice = str(tts_cfg.get("kokoro_fallback_voice", "af_heart")).strip() or "af_heart"
        speed = float(tts_cfg.get("kokoro_speed", 0.92))

        def _voice_lang(v: str) -> str:
            return "en-gb" if v.lower().startswith(("bm_", "bf_")) else "en-us"

        def _resolve_kokoro_voice(requested: str, available: list[str]) -> str:
            req = requested.strip().lower()
            if not available:
                return f"af_{req}" if "_" not in req else req
            by_low = {v.lower(): v for v in available}
            if req in by_low:
                return by_low[req]
            # Support short aliases like "sky" -> "af_sky"
            for pref in ("af_", "am_", "bf_", "bm_"):
                if f"{pref}{req}" in by_low:
                    return by_low[f"{pref}{req}"]
            for v in available:
                if v.lower().endswith(f"_{req}"):
                    return v
            fb = fallback_voice.strip().lower()
            if fb in by_low:
                return by_low[fb]
            return available[0]

        chosen_holder = {"voice": voice}

        def _run_kokoro() -> None:
            kokoro = self._get_kokoro_engine(cancel_event=cancel_event)
            voice_names: list[str] = []
            try:
                if hasattr(kokoro, "get_voices"):
                    voice_names = list(kokoro.get_voices())
                else:
                    avail = getattr(kokoro, "voices", None)
                    voice_names = list(avail.keys()) if hasattr(avail, "keys") else (list(avail) if avail is not None else [])
            except Exception:
                voice_names = []
            chosen_voice = _resolve_kokoro_voice(voice, voice_names)
            chosen_holder["voice"] = chosen_voice
            lang = _voice_lang(chosen_voice)

            chunks: list[np.ndarray] = []
            sample_rate = 24000
            for idx, seg in enumerate(script.segments):
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Kokoro synthesis cancelled")
                samples, sr = kokoro.create(
                    seg.text,
                    voice=chosen_voice,
                    speed=speed,
                    lang=lang,
                )
                sample_rate = int(sr)
                arr = np.asarray(samples, dtype=np.float32).reshape(-1)
                chunks.append(arr)
                pad_sec = 0.80 if idx == len(script.segments) - 1 else 0.50
                chunks.append(np.zeros(int(sample_rate * pad_sec), dtype=np.float32))

            combined = np.concatenate(chunks)
            output_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_wav), combined, sample_rate, subtype="PCM_16")

        self.db.add_log(
            "INFO",
            "TTS",
            f"Synthesizing 6 segments offline via Kokoro-82M ONNX (voice={voice}, speed={speed})...",
        )
        try:
            await asyncio.to_thread(_run_kokoro)
        except RuntimeError:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Kokoro synthesis cancelled")
            raise
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Kokoro synthesis cancelled")
        return f"kokoro-82m ({chosen_holder['voice']})"

    async def _synthesize_edge_tts(
        self,
        *,
        script: DocumentaryScript,
        output_wav: Path,
        job_dir: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> str:
        """Tier 3: Edge-TTS local fallback with 0.50s inter-segment & 0.80s tail silence."""
        import edge_tts

        tts_cfg = self.quota_guard.tts_config
        primary_voice = str(tts_cfg.get("edge_voice", "en-GB-RyanNeural"))
        fallback_voice = str(tts_cfg.get("edge_fallback_voice", "en-US-AndrewMultilingualNeural"))
        rate = str(tts_cfg.get("edge_rate", "-12%"))
        pitch = str(tts_cfg.get("edge_pitch", "-2Hz"))

        self.db.add_log(
            "INFO",
            "TTS",
            f"Synthesizing 6 segments via Edge-TTS fallback (voice={primary_voice}, rate={rate}, pitch={pitch})...",
        )

        edge_dir = job_dir / "edge_parts"
        edge_dir.mkdir(parents=True, exist_ok=True)
        target_sr = 48000
        chunks: list[np.ndarray] = []

        try:
            for idx, seg in enumerate(script.segments):
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Edge-TTS cancelled")

                mp3_path = edge_dir / f"seg_{idx:02d}.mp3"
                wav_path = edge_dir / f"seg_{idx:02d}.wav"

                try:
                    comm = edge_tts.Communicate(
                        text=seg.text,
                        voice=primary_voice,
                        rate=rate,
                        pitch=pitch,
                    )
                    await comm.save(str(mp3_path))
                except Exception:
                    comm = edge_tts.Communicate(
                        text=seg.text,
                        voice=fallback_voice,
                        rate=rate,
                        pitch=pitch,
                    )
                    await comm.save(str(mp3_path))

                rc, _, stderr = await run_tracked_subprocess(
                    [
                        resolve_binary_or_name("ffmpeg"),
                        "-y",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(mp3_path),
                        "-ar",
                        str(target_sr),
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    timeout=30.0,
                    cancel_event=cancel_event,
                )
                if rc != 0 or not wav_path.exists():
                    raise RuntimeError(f"FFmpeg decode failed for Edge-TTS segment {idx}: {stderr[:160]}")

                data, sr = await asyncio.to_thread(sf.read, str(wav_path), dtype="float32")
                arr = np.asarray(data, dtype=np.float32).reshape(-1)
                chunks.append(arr)
                pad_sec = 0.80 if idx == len(script.segments) - 1 else 0.50
                chunks.append(np.zeros(int(sr * pad_sec), dtype=np.float32))

            combined = np.concatenate(chunks)
            await asyncio.to_thread(
                lambda: sf.write(str(output_wav), combined, target_sr, subtype="PCM_16")
            )
            return "edge-tts"
        finally:
            safe_cleanup(edge_dir)

    async def _normalize_lufs(
        self,
        raw_wav: Path,
        master_wav: Path,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Normalize narration_raw.wav to broadcast -14 LUFS via FFmpeg loudnorm."""
        cmd = [
            resolve_binary_or_name("ffmpeg"),
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(master_wav),
        ]
        rc, _, stderr = await run_tracked_subprocess(
            cmd,
            timeout=90.0,
            cancel_event=cancel_event,
        )
        if rc != 0 or not master_wav.exists():
            raise RuntimeError(f"FFmpeg loudnorm normalization failed: {stderr.strip()[:200]}")

    async def fit_narration_duration(
        self,
        narration: NarrationResult,
        *,
        max_duration_sec: float,
        max_tempo: float = 1.18,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> NarrationResult:
        """Gently speed up oversized narration via pitch-preserving FFmpeg atempo so reserve footage stays intact."""
        cap = max(35.0, float(max_duration_sec))
        cur = float(narration.duration_sec)
        if cur <= cap + 0.35 or not narration.master_wav_path.exists():
            return narration

        needed_tempo = min(float(max_tempo), max(1.02, cur / cap))
        fitted_tmp = narration.master_wav_path.with_name("narration_fitted.wav")
        cmd = [
            resolve_binary_or_name("ffmpeg"),
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(narration.master_wav_path),
            "-af",
            f"atempo={needed_tempo:.4f},loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(fitted_tmp),
        ]
        rc, _, stderr = await run_tracked_subprocess(
            cmd,
            timeout=90.0,
            cancel_event=cancel_event,
        )
        if rc != 0 or not fitted_tmp.exists():
            self.db.add_log(
                "WARNING",
                "TTS",
                f"Gentle narration duration fit failed ({stderr.strip()[:140]}); keeping original {cur:.2f}s audio.",
            )
            return narration

        os.replace(fitted_tmp, narration.master_wav_path)
        new_dur = await self._probe_audio_duration(narration.master_wav_path, cancel_event=cancel_event)
        self.db.add_log(
            "INFO",
            "TTS",
            f"Auto-fitted oversized narration ({cur:.2f}s -> {new_dur:.2f}s via gentle atempo={needed_tempo:.2f}x) "
            f"to preserve unused footage reserve (safe cap={cap:.1f}s).",
        )
        return NarrationResult(
            raw_wav_path=narration.raw_wav_path,
            master_wav_path=narration.master_wav_path,
            tts_engine_used=narration.tts_engine_used,
            duration_sec=new_dur,
        )

    async def _probe_audio_duration(
        self,
        wav_path: Path,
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
            str(wav_path),
        ]
        rc, stdout, _ = await run_tracked_subprocess(
            cmd,
            timeout=20.0,
            cancel_event=cancel_event,
        )
        if rc == 0 and stdout.strip():
            return float(stdout.strip())
        # Pure-Python fallback via soundfile info
        info = sf.info(str(wav_path))
        return float(info.duration)
