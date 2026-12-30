"""Bioacoustic bird vocalization extractor, speech/music/silence gate, and end-of-video CTA splice utilities."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app import resolve_binary_or_name, run_tracked_subprocess, safe_cleanup


# Only authentic singing/melodious/vocal wild bird categories are eligible for the
# end-of-video natural bird-call showcase. Waterfowl (ducks, geese, swans, loons, grebes),
# waders (storks/bangau, herons, egrets, cranes, flamingos, avocets, oystercatchers),
# seabirds (pelicans, puffins, cormorants, razorbills, penguins, gulls), and raptors
# (eagles, hawks, falcons, voiceless vultures/condors) are strictly excluded.
VOCAL_SHOWCASE_ELIGIBLE_CATEGORIES: frozenset[str] = frozenset({"songbird", "parrot", "exotic"})
VOCAL_SHOWCASE_EXCLUDED_CATEGORIES: frozenset[str] = frozenset(
    {
        "waterfowl",
        "wader",
        "seabird",
        "raptor",
        "owl",
        "owls",
        "strigiformes",
        "poultry",
        "galliform",
        "gamebird",
        "ratite",
        "flightless_land",
    }
)

_NON_SINGING_BIRD_NAME_RE = re.compile(
    r"\b(?:"
    # Waterfowl / unggas air (bebek, angsa, itik, loon, grebe)
    r"ducks?|drakes?|mallards?|teals?|pintails?|eiders?|mergansers?|smews?|shelducks?|"
    r"geese|goose|swans?|loons?|divers?|grebes?|coots?|moorhens?|waterfowl|bebek|angsa|itik|"
    # Waders / bangau / burung rawa
    r"storks?|shoebills?|marabous?|jabirus?|herons?|egrets?|bitterns?|sunbitterns?|"
    r"cranes?|flamingos?|ibis(?:es)?|spoonbills?|avocets?|stilts?|oystercatchers?|"
    r"jacanas?|plovers?|sandpipers?|curlews?|lapwings?|godwits?|turnstones?|rails?|bangau|kuntul|cangak|"
    # Seabirds / burung laut
    r"pelicans?|cormorants?|shags?|anhingas?|puffins?|albatross(?:es)?|boob(?:y|ies)|"
    r"gannets?|frigatebirds?|terns?|skimmers?|tropicbirds?|murres?|guillemots?|"
    r"razorbills?|penguins?|kittiwakes?|gulls?|seagulls?|petrels?|shearwaters?|skuas?|auks?|"
    # Raptors & voiceless New World vultures / condors
    r"eagles?|hawks?|falcons?|kites?|ospreys?|vultures?|condors?|harriers?|buzzards?|"
    r"kestrels?|hobb(?:y|ies)|sparrowhawks?|goshawks?|caracaras?|secretarybirds?|elang|rajawali|"
    # Non-singing / harsh-croak / silent exceptions even inside songbird/exotic
    r"ravens?|crows?|rooks?|hoatzins?|crowned\s+pigeons?|hummingbirds?"
    r")\b",
    re.IGNORECASE,
)

_NON_SINGING_BIRD_GENUS_RE = re.compile(
    r"\b(?:"
    # Waterfowl genera
    r"anas|aix|cygnus|anser|branta|mergus|mergellus|somateria|gavia|podiceps|tadorna|"
    r"aythya|clangula|histrionicus|lophodytes|merganetta|sibirionetta|fulica|"
    # Wader / stork / heron / flamingo / crane genera
    r"ciconia|balaeniceps|leptoptilos|ephippiorhynchus|jabiru|ardea|egretta|nycticorax|"
    r"grus|balearica|antigone|phoenicopterus|platalea|eudocimus|recurvirostra|himantopus|"
    r"haematopus|actophilornis|eurypyga|charadrius|vanellus|numenius|"
    # Seabird genera
    r"fratercula|diomedea|thalassarche|sula|morus|fregata|pelecanus|sterna|larosterna|"
    r"rynchops|phaethon|phalacrocorax|uria|alca|aptenodytes|pygoscelis|eudyptes|rissa|larus|"
    # Raptor / vulture / condor genera
    r"harpia|aquila|haliaeetus|falco|buteo|accipiter|milvus|pandion|gypaetus|vultur|"
    r"sagittarius|stephanoaetus|spilornis|polemaetus|terathopius|parabuteo|gyps|cathartes|"
    # Silent / non-song exotic/corvid genera
    r"corvus|opisthocomus|goura|ensifera|archilochus"
    r")\b",
    re.IGNORECASE,
)


_VOCAL_MARINE_RE = re.compile(
    r"\b(humpback|orca|killer\s+whale|sperm\s+whale|beluga|narwhal|dolphin|whale|snapping\s+shrimp)\b",
    re.IGNORECASE,
)
_VOCAL_MAMMAL_RE = re.compile(
    r"\b(wolf|wolves|lion|tiger|gibbon|howler|macaque|elk|otter|sea\s+lion|seal|elephant|coyote|hyena|chimpanzee|gorilla|lemur)\b",
    re.IGNORECASE,
)
_VOCAL_INSECT_RE = re.compile(
    r"\b(cicada|cricket|katydid|honeybee|bumblebee|bee)\b",
    re.IGNORECASE,
)
_VOCAL_REPTILE_RE = re.compile(
    r"\b(frog|toad|bullfrog|tokay|gecko|crocodile|alligator)\b",
    re.IGNORECASE,
)
_AUDIBLE_EARTH_RE = re.compile(
    r"\b(volcano|lava|eruption|geyser|glacier|waterfall|falls|lightning|storm|waves)\b",
    re.IGNORECASE,
)


def is_vocal_showcase_eligible_species(species: Optional[dict[str, Any]]) -> bool:
    """Return True ONLY for species/subjects that naturally produce authentic vocalizations or iconic natural sound."""
    if not isinstance(species, dict):
        return False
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

    theme = resolve_theme_id(species)
    common = str(species.get("common_name") or "").strip()
    sci = str(species.get("scientific_name") or "").strip()
    blob = f"{common} {sci}"

    if theme != THEME_BIRDS:
        if theme == THEME_FLORA_FUNGI:
            return False
        if theme == THEME_MARINE:
            return bool(_VOCAL_MARINE_RE.search(blob))
        if theme == THEME_MAMMALS:
            return bool(_VOCAL_MAMMAL_RE.search(blob))
        if theme == THEME_INSECTS:
            return bool(_VOCAL_INSECT_RE.search(blob))
        if theme == THEME_REPTILES:
            return bool(_VOCAL_REPTILE_RE.search(blob))
        if theme == THEME_EARTH_WONDERS:
            return bool(_AUDIBLE_EARTH_RE.search(blob))
        return False

    cat = str(species.get("category") or "").strip().lower().replace(" ", "_")
    if cat in VOCAL_SHOWCASE_EXCLUDED_CATEGORIES:
        return False
    if common and _NON_SINGING_BIRD_NAME_RE.search(common):
        return False
    if sci and _NON_SINGING_BIRD_GENUS_RE.search(sci):
        return False
    if cat:
        return cat in VOCAL_SHOWCASE_ELIGIBLE_CATEGORIES
    return True


def species_requires_visible_singing(species: Optional[dict[str, Any]]) -> bool:
    """True for parrot/exotic (must be visibly calling on screen); False for songbirds & non-bird audio themes."""
    if not isinstance(species, dict):
        return True
    from app.themes import THEME_BIRDS, resolve_theme_id

    if resolve_theme_id(species) != THEME_BIRDS:
        return False
    cat = str(species.get("category") or "").strip().lower().replace(" ", "_")
    return cat != "songbird"


@dataclass(frozen=True)
class VocalizationAIAuditResult:
    """Multimodal AI bioacoustic purity audit verdict (rejects music, speech, shutter clicks, surf, wrong bird)."""

    accepted: bool
    pure_bird_vocalization: bool
    has_music: bool
    has_human_speech: bool
    has_non_bird_noise: bool
    matches_target_species: bool
    confidence: float
    what_you_hear: str
    model_used: str = ""
    reject_reason: str = ""


@dataclass(frozen=True)
class VocalizationAcousticReport:
    """Pure-NumPy/SciPy bioacoustic analysis summary for a candidate audio window."""

    accepted: bool
    score: float
    rms_db: float
    peak: float
    bird_band_ratio: float
    bird_high_ratio: float
    low_bass_ratio: float
    p25_flatness: float
    modulation_ratio: float
    active_ratio: float
    reason: str = ""


@dataclass
class VocalizationShowcase:
    """Verified clean original bird singing/calling showcase placed right before the closing CTA."""

    clip: Any  # DownloadedClipSegment
    trim_start: float
    duration: float
    audio_wav_path: Path
    species_name: str
    insert_at_sec: float = 0.0
    score: float = 0.0
    bird_band_ratio: float = 0.0
    low_bass_ratio: float = 0.0
    source_reason: str = ""


def analyze_bird_vocalization_audio(
    mono: np.ndarray,
    sr: int = 16000,
) -> VocalizationAcousticReport:
    """Score a mono audio window and reject silence, broadband wind/noise, or bass-heavy background music."""
    if mono is None or mono.size < max(1600, int(sr * 1.5)):
        return VocalizationAcousticReport(
            accepted=False,
            score=0.0,
            rms_db=-120.0,
            peak=0.0,
            bird_band_ratio=0.0,
            bird_high_ratio=0.0,
            low_bass_ratio=0.0,
            p25_flatness=1.0,
            modulation_ratio=0.0,
            active_ratio=0.0,
            reason="clip_too_short",
        )

    sig = np.asarray(mono, dtype=np.float32).reshape(-1)
    sig = sig - float(sig.mean())
    peak = float(np.max(np.abs(sig)))
    rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
    rms_db = float(20.0 * math.log10(max(1e-6, rms)))

    if rms_db < -42.0 or peak < 0.03:
        return VocalizationAcousticReport(
            accepted=False,
            score=0.0,
            rms_db=round(rms_db, 2),
            peak=round(peak, 4),
            bird_band_ratio=0.0,
            bird_high_ratio=0.0,
            low_bass_ratio=0.0,
            p25_flatness=1.0,
            modulation_ratio=0.0,
            active_ratio=0.0,
            reason="too_quiet_or_silent",
        )

    n_fft = 1024
    hop = 512
    n_frames = max(0, (sig.size - n_fft) // hop + 1)
    if n_frames < 8:
        return VocalizationAcousticReport(
            accepted=False,
            score=0.0,
            rms_db=round(rms_db, 2),
            peak=round(peak, 4),
            bird_band_ratio=0.0,
            bird_high_ratio=0.0,
            low_bass_ratio=0.0,
            p25_flatness=1.0,
            modulation_ratio=0.0,
            active_ratio=0.0,
            reason="insufficient_frames",
        )

    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = sig[idx] * win[None, :]
    spec_power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    mask_total = (freqs >= 40.0) & (freqs <= min(7800.0, sr * 0.49))
    mask_bass = (freqs >= 40.0) & (freqs < 280.0)
    mask_low_mid = (freqs >= 220.0) & (freqs < 950.0)
    mask_bird = (freqs >= 420.0) & (freqs <= min(7800.0, sr * 0.49))
    mask_high = (freqs >= 1400.0) & (freqs <= min(7800.0, sr * 0.49))

    e_total = float(spec_power[:, mask_total].sum()) + 1e-12
    e_bass = float(spec_power[:, mask_bass].sum())
    e_low_mid = float(spec_power[:, mask_low_mid].sum())
    e_bird = float(spec_power[:, mask_bird].sum())
    e_high = float(spec_power[:, mask_high].sum())

    low_bass_ratio = e_bass / e_total
    low_mid_ratio = e_low_mid / e_total
    bird_band_ratio = e_bird / e_total
    bird_high_ratio = e_high / e_total

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    max_frms = float(np.max(frame_rms))
    active_mask = (frame_rms >= max(0.012, max_frms * 0.18))
    active_count = int(active_mask.sum())
    active_ratio = active_count / float(n_frames)

    p90_rms = float(np.percentile(frame_rms, 90))
    p15_rms = float(np.percentile(frame_rms, 15))
    modulation_ratio = p90_rms / max(1e-5, p15_rms)

    # Wiener spectral flatness inside the avian vocalization band (low = crisp tonal chirps/calls, high = flat noise)
    bird_bins = spec_power[active_mask][:, mask_bird] if active_count >= 4 else spec_power[:, mask_bird]
    geo_mean = np.exp(np.mean(np.log(bird_bins + 1e-12), axis=1))
    arith_mean = np.mean(bird_bins, axis=1) + 1e-12
    flatness_per_frame = geo_mean / arith_mean
    p25_flatness = float(np.percentile(flatness_per_frame, 25))
    broadband_active_frac = float(np.mean(flatness_per_frame > 0.35))

    reason = ""
    if low_bass_ratio > 0.22:
        reason = "heavy_bass_or_music"
    elif bird_band_ratio < 0.62:
        reason = "low_bird_band_energy"
    elif active_count < 6 or active_ratio < 0.06:
        reason = "insufficient_vocalization_activity"
    elif active_ratio > 0.88:
        reason = "continuous_ambient_or_music"
    elif p25_flatness > 0.22:
        reason = "broadband_noise_not_bird_call"
    elif broadband_active_frac > 0.55:
        reason = "impulsive_clicks_or_water_noise"
    elif modulation_ratio < 1.90:
        reason = "flat_continuous_sound_or_music"
    elif low_mid_ratio > 0.62 and bird_high_ratio < 0.15 and active_ratio > 0.60:
        reason = "low_mid_music_or_pad"

    if reason:
        return VocalizationAcousticReport(
            accepted=False,
            score=0.0,
            rms_db=round(rms_db, 2),
            peak=round(peak, 4),
            bird_band_ratio=round(bird_band_ratio, 3),
            bird_high_ratio=round(bird_high_ratio, 3),
            low_bass_ratio=round(low_bass_ratio, 3),
            p25_flatness=round(p25_flatness, 4),
            modulation_ratio=round(modulation_ratio, 2),
            active_ratio=round(active_ratio, 3),
            reason=reason,
        )

    # Score 0..10 favoring clean high-band avian tonality, crisp dynamic phrasing, and minimal bass bleed
    tonality = max(0.0, min(1.0, (0.22 - p25_flatness) / 0.20))
    mod_score = max(0.0, min(1.0, math.log1p(max(0.0, modulation_ratio - 1.9)) / 2.2))
    bass_clean = max(0.0, min(1.0, (0.22 - low_bass_ratio) / 0.22))
    act_balance = 1.0 - abs(min(0.82, max(0.15, active_ratio)) - 0.45) / 0.45
    score = round(
        10.0
        * (
            0.30 * bird_band_ratio
            + 0.20 * min(1.0, bird_high_ratio * 1.25)
            + 0.24 * tonality
            + 0.14 * mod_score
            + 0.08 * bass_clean
            + 0.04 * max(0.0, act_balance)
        ),
        2,
    )
    return VocalizationAcousticReport(
        accepted=True,
        score=min(10.0, max(1.0, score)),
        rms_db=round(rms_db, 2),
        peak=round(peak, 4),
        bird_band_ratio=round(bird_band_ratio, 3),
        bird_high_ratio=round(bird_high_ratio, 3),
        low_bass_ratio=round(low_bass_ratio, 3),
        p25_flatness=round(p25_flatness, 4),
        modulation_ratio=round(modulation_ratio, 2),
        active_ratio=round(active_ratio, 3),
        reason="clean_bird_vocalization",
    )


def find_top_vocalization_windows_in_signal(
    mono: np.ndarray,
    *,
    sr: int = 16000,
    window_sec: float = 4.2,
    step_sec: float = 1.0,
    max_windows: int = 2,
    min_score: float = 5.8,
) -> list[tuple[float, float, VocalizationAcousticReport]]:
    """Return up to max_windows non-overlapping top-scoring candidate bird-call windows in a mono track."""
    total_sec = mono.size / float(max(1, sr))
    if total_sec < 3.4:
        return []

    win_dur = min(float(window_sec), total_sec)
    win_samples = int(round(win_dur * sr))
    step_samples = max(sr // 2, int(round(step_sec * sr)))

    starts = list(range(0, max(1, mono.size - win_samples + 1), step_samples))
    tail_start = max(0, mono.size - win_samples)
    if tail_start not in starts:
        starts.append(tail_start)

    scored: list[tuple[float, float, VocalizationAcousticReport]] = []
    for s_idx in starts:
        chunk = mono[s_idx : s_idx + win_samples]
        rep = analyze_bird_vocalization_audio(chunk, sr=sr)
        if not rep.accepted or rep.score < float(min_score):
            continue
        st_sec = round(s_idx / float(sr), 3)
        en_sec = round(min(total_sec, st_sec + win_dur), 3)
        scored.append((st_sec, en_sec, rep))

    scored.sort(key=lambda item: -item[2].score)
    picked: list[tuple[float, float, VocalizationAcousticReport]] = []
    for cand in scored:
        if any(abs(cand[0] - p[0]) < max(2.0, win_dur * 0.6) for p in picked):
            continue
        picked.append(cand)
        if len(picked) >= max(1, int(max_windows)):
            break
    return picked


def find_best_vocalization_window_in_signal(
    mono: np.ndarray,
    *,
    sr: int = 16000,
    window_sec: float = 4.2,
    step_sec: float = 1.0,
) -> Optional[tuple[float, float, VocalizationAcousticReport]]:
    """Slide a window across a clip's mono track to locate the cleanest natural bird-call segment."""
    wins = find_top_vocalization_windows_in_signal(
        mono,
        sr=sr,
        window_sec=window_sec,
        step_sec=step_sec,
        max_windows=1,
        min_score=4.5,
    )
    return wins[0] if wins else None


_NON_SPEECH_ANNOTATION_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def detect_human_speech_in_wav(
    wav_path: Path,
    subtitle_engine: Any = None,
) -> tuple[bool, str]:
    """Run local faster-whisper speech guard to reject any clip containing human narrator/host voice."""
    if subtitle_engine is None or not wav_path.exists():
        return False, ""
    try:
        model, _ = subtitle_engine._load_whisper_model()
        audio_input = subtitle_engine._load_whisper_audio_input(wav_path)
        model_name = str(getattr(subtitle_engine, "model_name", "base.en") or "").lower()
        transcribe_kwargs: dict[str, Any] = {
            "word_timestamps": False,
            "vad_filter": False,
            "beam_size": 1,
            "best_of": 1,
            "condition_on_previous_text": False,
        }
        if model_name.endswith(".en"):
            transcribe_kwargs["language"] = "en"
        segments_iter, _ = model.transcribe(audio_input, **transcribe_kwargs)
        spoken_chunks: list[str] = []
        for seg in segments_iter:
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_lp = float(getattr(seg, "avg_logprob", -0.5) or -0.5)
            txt = _NON_SPEECH_ANNOTATION_RE.sub("", str(getattr(seg, "text", "") or "")).strip()
            alpha_words = [w for w in re.findall(r"[A-Za-z]+", txt) if len(w) >= 2]
            if not alpha_words:
                continue
            # Reject whenever Whisper detects confident human speech
            if no_speech < 0.65 and avg_lp > -1.05:
                spoken_chunks.append(" ".join(alpha_words))
        if spoken_chunks:
            return True, f"human_speech_detected: {' '.join(spoken_chunks)[:60]}"
    except Exception:
        # Fail-safe: if Whisper fails to inspect, do not crash the job; reject conservatively
        return True, "speech_check_error"
    return False, ""


def _build_audio_purity_prompt(species: dict[str, Any]) -> str:
    from app.themes import THEME_BIRDS, THEME_EARTH_WONDERS, get_theme_profile, resolve_theme_id

    common = str(species.get("common_name") or "Wild Bird").strip()
    sci = str(species.get("scientific_name") or "").strip()
    cat = str(species.get("category") or "songbird").strip()
    species_desc = f"{common} ({sci}, category: {cat})" if sci else f"{common} (category: {cat})"
    theme = resolve_theme_id(species)
    if theme != THEME_BIRDS:
        prof = get_theme_profile(theme)
        sound_kind = (
            f"authentic natural geological/environmental sound of {common} (lava crackle, glacier crack, geyser jet, waterfall roar, or thunder)"
            if theme == THEME_EARTH_WONDERS
            else f"authentic natural wild vocalization/call of {common} ({prof.subject_noun})"
        )
        return (
            f"You are an ULTRA-STRICT BBC Earth natural audio purity auditor.\n"
            f"Target subject on screen: {species_desc} (theme: {prof.label_en}).\n"
            f"Listen carefully to this ~4-second audio clip. ACCEPT (pure_bird_vocalization = true) ONLY if EVERY SINGLE rule holds:\n"
            f"1. Clear, prominent, {sound_kind} is clearly audible.\n"
            f"2. ZERO background music or musical instruments of ANY kind (NO piano, strings, synth, ambient pad, drums, soundtrack).\n"
            f"3. ZERO human voices in ANY language (NO narrator, talking, whispering, chatter, laughter).\n"
            f"4. ZERO distracting artificial/man-made noise (NO camera shutter clicks, mic handling thumps, engines, traffic, sirens).\n"
            f"5. The sound genuinely matches {common}.\n"
            f"When in doubt, ALWAYS REJECT (pure_bird_vocalization = false).\n"
            f"Return STRICT JSON ONLY with exact keys:\n"
            f'{{"pure_bird_vocalization": bool, "has_music": bool, "has_human_speech": bool, '
            f'"has_non_bird_noise": bool, "matches_target_species_plausibly": bool, '
            f'"confidence": 0.0, "what_you_hear": "short factual description"}}'
        )
    return (
        f"You are an ULTRA-STRICT BBC Earth wildlife bioacoustics purity auditor.\n"
        f"Target wild bird on screen: {species_desc}.\n"
        f"Listen carefully to this ~4-second audio clip. ACCEPT (pure_bird_vocalization = true) ONLY if EVERY SINGLE rule holds:\n"
        f"1. Clear, prominent, authentic wild bird singing, chirping, warbling, whistling, or calling is clearly audible.\n"
        f"2. ZERO background music or musical instruments of ANY kind — NO piano, violin, strings, acoustic guitar, harp, flute, "
        f"synthesizer, ambient pad, drums, beat, chimes, or documentary soundtrack, EVEN FAINTLY in the background!\n"
        f"3. ZERO human voices in ANY language — NO narrator, talking, whispering, chatter, coughing, footsteps, laughter, or applause.\n"
        f"4. ZERO distracting non-bird noise — NO camera shutter clicks, handling thumps, roaring wind/mic buffeting, loud water splashes, "
        f"ocean waves/surf, traffic, engines, sirens, cicadas/insects drowning out the bird, or chaotic seabird/waterfowl noise.\n"
        f"5. The vocalization plausibly matches the target species ({common}) rather than a silent bird with unrelated background noise.\n"
        f"When in doubt, ALWAYS REJECT (pure_bird_vocalization = false).\n"
        f"Return STRICT JSON ONLY with exact keys:\n"
        f'{{"pure_bird_vocalization": bool, "has_music": bool, "has_human_speech": bool, '
        f'"has_non_bird_noise": bool, "matches_target_species_plausibly": bool, '
        f'"confidence": 0.0, "what_you_hear": "short factual description"}}'
    )


def _evaluate_ai_audio_verdict(raw_data: Any, *, model_used: str) -> VocalizationAIAuditResult:
    """Parse AI audio purity JSON strictly fail-closed."""
    if not isinstance(raw_data, dict):
        return VocalizationAIAuditResult(
            accepted=False,
            pure_bird_vocalization=False,
            has_music=True,
            has_human_speech=False,
            has_non_bird_noise=True,
            matches_target_species=False,
            confidence=0.0,
            what_you_hear="malformed_ai_audio_payload",
            model_used=model_used,
            reject_reason="malformed_ai_audio_payload",
        )
    pure = bool(raw_data.get("pure_bird_vocalization", False))
    has_music = bool(raw_data.get("has_music", True))
    has_speech = bool(raw_data.get("has_human_speech", True))
    has_noise = bool(raw_data.get("has_non_bird_noise", True))
    matches_sp = bool(raw_data.get("matches_target_species_plausibly", False))
    try:
        conf = float(raw_data.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    heard = str(raw_data.get("what_you_hear") or "").strip()[:140]

    reasons: list[str] = []
    if has_music:
        reasons.append("music_or_backsound")
    if has_speech:
        reasons.append("human_speech")
    if has_noise:
        reasons.append("non_bird_noise")
    if not matches_sp:
        reasons.append("species_mismatch")
    if not pure:
        reasons.append("not_pure_bird_song")
    if conf < 0.85:
        reasons.append(f"low_confidence({conf:.2f})")

    accepted = not reasons
    return VocalizationAIAuditResult(
        accepted=accepted,
        pure_bird_vocalization=pure,
        has_music=has_music,
        has_human_speech=has_speech,
        has_non_bird_noise=has_noise,
        matches_target_species=matches_sp,
        confidence=round(conf, 3),
        what_you_hear=heard,
        model_used=model_used,
        reject_reason=", ".join(reasons),
    )


async def audit_vocalization_audio_with_ai(
    *,
    wav_path: Path,
    species: dict[str, Any],
    quota_guard: Any,
    cost_tracker: Any = None,
    cancel_event: Optional[asyncio.Event] = None,
    on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
) -> VocalizationAIAuditResult:
    """Verify 4s WAV is 100% pure bird song (0 music/speech/noise) via Gemini Free Tier -> Aivene gemini-3.1-flash-lite."""
    from google import genai
    from google.genai import types

    from app.aivene_client import (
        AiveneAuthOrBillingError,
        call_aivene_json_sync,
        extract_json_payload,
        is_aivene_configured,
    )
    from app.quota_guard import AiveneFallbackRequired, GlobalAutoStopError

    if not wav_path.exists() or wav_path.stat().st_size < 8000:
        return VocalizationAIAuditResult(
            accepted=False,
            pure_bird_vocalization=False,
            has_music=False,
            has_human_speech=False,
            has_non_bird_noise=True,
            matches_target_species=False,
            confidence=0.0,
            what_you_hear="missing_or_empty_wav",
            reject_reason="missing_or_empty_wav",
        )

    wav_bytes = wav_path.read_bytes()
    prompt = _build_audio_purity_prompt(species)

    # 1. Primary: Try ALL active Google Gemini Free Tier models via QuotaGuard first ($0)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
    if has_gemini:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=35_000),
        )

        def _gemini_audio_call(model_id: str) -> tuple[Any, Any]:
            audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
            cfg = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                max_output_tokens=256,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            )
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=[audio_part, prompt],
                    config=cfg,
                )
            except Exception as exc:
                err_low = str(exc).lower()
                if "400" in err_low or "invalid_argument" in err_low or "thinking" in err_low:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=[audio_part, prompt],
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                            max_output_tokens=256,
                        ),
                    )
                else:
                    raise
            raw_txt = (getattr(resp, "text", None) or "").strip()
            return extract_json_payload(raw_txt), resp

        try:
            (parsed, raw_resp), model_used = await quota_guard.execute_with_routing(
                "vision",
                _gemini_audio_call,
                cancel_event=cancel_event,
                on_cooldown_wait=on_cooldown_wait,
                call_timeout_sec=35.0,
            )
            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="vision",
                    model_id=model_used,
                    response=raw_resp,
                    note="vocalization_audio_audit",
                )
            return _evaluate_ai_audio_verdict(parsed, model_used=model_used)
        except asyncio.CancelledError:
            raise
        except (AiveneFallbackRequired, GlobalAutoStopError):
            pass
        except Exception:
            pass

    # 2. Fallback: Aivene audio-capable model (gemini-3.1-flash-lite — verified on piano/shutter/surf/bird!)
    aivene_cfg = (
        getattr(quota_guard, "aivene_config", None)
        or (quota_guard.settings.get("aivene_config") if hasattr(quota_guard, "settings") else None)
        or {}
    )
    if bool(aivene_cfg.get("enabled", True)) and is_aivene_configured():
        audio_model = str(aivene_cfg.get("audio_audit_model") or "gemini-3.1-flash-lite").strip()
        base_url = str(aivene_cfg.get("base_url") or "").strip() or None
        try:
            parsed, aiv_resp, used_mod = await asyncio.wait_for(
                asyncio.to_thread(
                    call_aivene_json_sync,
                    model_id=audio_model,
                    prompt=prompt,
                    audio_bytes=wav_bytes,
                    audio_format="wav",
                    temperature=0.0,
                    max_output_tokens=256,
                    base_url=base_url,
                    timeout_sec=35.0,
                    disable_reasoning=True,
                ),
                timeout=40.0,
            )
            if hasattr(quota_guard, "record_aivene_call"):
                quota_guard.record_aivene_call("vision", used_mod)
            tagged_model = f"aivene/{used_mod}"
            if cost_tracker is not None:
                cost_tracker.record_response(
                    stage="vision",
                    model_id=tagged_model,
                    response=aiv_resp,
                    note="vocalization_audio_audit",
                )
            return _evaluate_ai_audio_verdict(parsed, model_used=tagged_model)
        except AiveneAuthOrBillingError:
            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    # Fail-closed: never ship unverified original audio if AI purity gate could not run
    return VocalizationAIAuditResult(
        accepted=False,
        pure_bird_vocalization=False,
        has_music=True,
        has_human_speech=False,
        has_non_bird_noise=True,
        matches_target_species=False,
        confidence=0.0,
        what_you_hear="ai_audio_audit_unavailable",
        reject_reason="ai_audio_audit_unavailable",
    )


async def extract_and_verify_bird_vocalization(
    *,
    species: dict[str, Any],
    cleaned_clips: Sequence[Any],
    job_dir: Path,
    subtitle_engine: Any = None,
    db: Any = None,
    target_duration_sec: float = 4.4,
    cancel_event: Optional[asyncio.Event] = None,
    quota_guard: Any = None,
    cost_tracker: Any = None,
    on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
) -> Optional[VocalizationShowcase]:
    """Scan Stage-2 clips to pick ONE 100% pure bird song showcase (species-gated + bioacoustic + Whisper + AI audio)."""
    species_name = str(species.get("common_name") or "Wild Bird").strip()
    species_cat = str(species.get("category") or "").strip().lower()

    # Layer 1: Ornithological species eligibility gate (blocks ducks, geese, swans, storks, herons, seabirds, raptors!)
    if not is_vocal_showcase_eligible_species(species):
        if db is not None:
            db.add_log(
                "INFO",
                "VOCAL",
                f"Skipped natural vocalization showcase for [{species_name}] ({species_cat or 'non-songbird'}): "
                f"non-singing bird family (prevents false vocalization on waterfowl/waders/seabirds/raptors).",
            )
        return None

    audio_clips = [
        c
        for c in cleaned_clips
        if bool(getattr(c, "has_audio_track", False))
        and c.duration >= 3.6
        and Path(c.file_path).exists()
    ]
    if not audio_clips:
        return None

    def _is_visibly_singing(clip: Any) -> bool:
        return bool(getattr(clip, "has_bird_vocalization", False)) or (
            "singing_calling" in (getattr(clip, "behavior_highlights", ()) or ())
        )

    # Layer 1B: Parrots & exotic birds MUST be visibly calling on screen; true songbirds prioritize visibly singing clips
    # and only check at most 1 non-tagged fallback clip if Vision missed open beak between sampled frames.
    if species_requires_visible_singing(species):
        audio_clips = [c for c in audio_clips if _is_visibly_singing(c)]
        if not audio_clips:
            if db is not None:
                db.add_log(
                    "INFO",
                    "VOCAL",
                    f"Skipped natural vocalization for [{species_name}]: no clip shows bird visibly calling/singing.",
                )
            return None
    else:
        vis_clips = [c for c in audio_clips if _is_visibly_singing(c)]
        if vis_clips:
            audio_clips = vis_clips
        else:
            audio_clips.sort(
                key=lambda c: (
                    0 if c.action_tag in ("social_courtship", "closing_shot", "hook_behavior") else 1,
                    -float(c.visual_quality_score),
                    -float(c.duration),
                )
            )
            audio_clips = audio_clips[:1]

    audio_clips.sort(
        key=lambda c: (
            0 if _is_visibly_singing(c) else 1,
            0 if c.action_tag in ("social_courtship", "closing_shot", "hook_behavior") else 1,
            -float(c.visual_quality_score),
            -float(c.duration),
        )
    )

    vocal_dir = job_dir / "vocalization_probe"
    vocal_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_binary_or_name("ffmpeg")

    best_showcase: Optional[VocalizationShowcase] = None

    for idx, clip in enumerate(audio_clips[:3]):
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Vocalization scan cancelled")

        probe_wav = vocal_dir / f"cand_{idx:02d}_16k.wav"
        rc, _, _ = await run_tracked_subprocess(
            [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{clip.local_start_sec:.3f}",
                "-t",
                f"{clip.duration:.3f}",
                "-i",
                str(clip.file_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(probe_wav),
            ],
            timeout=25.0,
            cancel_event=cancel_event,
        )
        if rc != 0 or not probe_wav.exists() or probe_wav.stat().st_size < 16_000:
            continue

        def _analyze_file(path: Path) -> list[tuple[float, float, VocalizationAcousticReport]]:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            return find_top_vocalization_windows_in_signal(
                data,
                sr=int(sr),
                window_sec=min(float(target_duration_sec), max(3.6, float(clip.duration))),
                step_sec=1.0,
                max_windows=2,
                min_score=5.8,
            )

        windows = await asyncio.to_thread(_analyze_file, probe_wav)
        if not windows:
            continue

        for w_idx, (rel_start, rel_end, report) in enumerate(windows):
            win_dur = round(rel_end - rel_start, 3)
            abs_local_start = round(float(clip.local_start_sec) + rel_start, 3)
            if abs_local_start + win_dur > float(clip.local_end_sec) + 0.05:
                win_dur = round(max(0.0, float(clip.local_end_sec) - abs_local_start), 3)
            if win_dur < 3.4:
                continue

            # Slice exact candidate window to verify ZERO human speech & ZERO music/noise
            win_check_wav = vocal_dir / f"cand_{idx:02d}_w{w_idx}_16k.wav"
            rc_w, _, _ = await run_tracked_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{abs_local_start:.3f}",
                    "-t",
                    f"{win_dur:.3f}",
                    "-i",
                    str(clip.file_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(win_check_wav),
                ],
                timeout=20.0,
                cancel_event=cancel_event,
            )
            if rc_w != 0 or not win_check_wav.exists():
                continue

            # Layer 3: Local faster-whisper human speech gate
            has_speech, speech_reason = await asyncio.to_thread(
                detect_human_speech_in_wav,
                win_check_wav,
                subtitle_engine,
            )
            if has_speech:
                if db is not None:
                    db.add_log(
                        "INFO",
                        "VOCAL",
                        f"Skipped original audio [{clip.video_id} @ {abs_local_start:.1f}s]: {speech_reason}.",
                    )
                continue

            # Layer 4: Multimodal AI Audio Purity Gate (catches piano/strings/flute BGM, shutter clicks, surf, chatter!)
            ai_verdict_note = ""
            if quota_guard is not None:
                ai_audit = await audit_vocalization_audio_with_ai(
                    wav_path=win_check_wav,
                    species=species,
                    quota_guard=quota_guard,
                    cost_tracker=cost_tracker,
                    cancel_event=cancel_event,
                    on_cooldown_wait=on_cooldown_wait,
                )
                if not ai_audit.accepted:
                    if db is not None:
                        db.add_log(
                            "INFO",
                            "VOCAL",
                            f"AI audio gate rejected [{clip.video_id} @ {abs_local_start:.1f}s] "
                            f"({ai_audit.reject_reason}; heard: '{ai_audit.what_you_hear}')",
                        )
                    continue
                ai_verdict_note = f", ai_audio=PURE ({ai_audit.model_used}, conf={ai_audit.confidence:.2f})"

            # Layer 5: Polish pure bird vocalization to crisp broadcast stereo 48kHz WAV (highpass 300Hz, -16 LUFS)
            polished_wav = job_dir / "bird_vocalization_showcase.wav"
            fade_out_st = max(0.3, win_dur - 0.35)
            af_chain = (
                f"highpass=f=300,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d=0.25,"
                f"afade=t=out:st={fade_out_st:.3f}:d=0.35"
            )
            rc_p, _, _ = await run_tracked_subprocess(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{abs_local_start:.3f}",
                    "-t",
                    f"{win_dur:.3f}",
                    "-i",
                    str(clip.file_path),
                    "-vn",
                    "-af",
                    af_chain,
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s16le",
                    str(polished_wav),
                ],
                timeout=30.0,
                cancel_event=cancel_event,
            )
            if rc_p != 0 or not polished_wav.exists() or polished_wav.stat().st_size < 20_000:
                continue

            best_showcase = VocalizationShowcase(
                clip=clip,
                trim_start=abs_local_start,
                duration=win_dur,
                audio_wav_path=polished_wav,
                species_name=species_name,
                score=report.score,
                bird_band_ratio=report.bird_band_ratio,
                low_bass_ratio=report.low_bass_ratio,
                source_reason=(
                    "vision_singing_ai_verified"
                    if _is_visibly_singing(clip) and quota_guard is not None
                    else (
                        "vision_singing_verified"
                        if _is_visibly_singing(clip)
                        else ("bioacoustic_ai_verified" if quota_guard is not None else "bioacoustic_verified")
                    )
                ),
            )
            if db is not None:
                db.add_log(
                    "INFO",
                    "VOCAL",
                    f"Verified pure natural bird vocalization [{clip.video_id} @ {abs_local_start:.1f}s, {win_dur:.1f}s] "
                    f"(score={report.score:.1f}/10, bird_band={report.bird_band_ratio * 100:.0f}%, "
                    f"bass={report.low_bass_ratio * 100:.0f}%, speech=0{ai_verdict_note}) -> "
                    f"placing before closing CTA (0% voice-over & 0% BGM overlap).",
                )
            break

        if best_showcase is not None:
            break

    safe_cleanup(vocal_dir)
    return best_showcase


def find_cta_split_timestamp(
    words: Sequence[Any],
    aligned_segments: Sequence[Any],
    total_audio_duration: float,
    *,
    min_cta_tail_sec: float = 2.2,
) -> float:
    """Locate the exact clean pause right BEFORE the spoken Like & Subscribe CTA sentence at the end of narration."""
    total_dur = max(1.0, float(total_audio_duration))
    if not aligned_segments:
        return max(0.0, round(total_dur - 4.0, 3))

    closing = aligned_segments[-1]
    closing_start = float(closing.seg_start)

    # Search Whisper words inside closing_shot for the final Like/Subscribe CTA sentence boundary
    closing_words = [
        w for w in words if float(getattr(w, "start", 0.0)) >= max(0.0, closing_start - 0.25)
    ]
    if closing_words:
        cta_anchor_idx: Optional[int] = None
        for i, wt in enumerate(closing_words):
            tok = re.sub(r"[^a-z]", "", str(getattr(wt, "word", "")).lower())
            if tok in ("like", "subscribe"):
                cta_anchor_idx = i
                break

        if cta_anchor_idx is not None:
            # Walk backward to the start of the sentence containing 'like'/'subscribe'
            sent_start_idx = 0
            for j in range(cta_anchor_idx - 1, -1, -1):
                raw_w = str(getattr(closing_words[j], "word", "")).strip()
                if raw_w.endswith((".", "!", "?")):
                    sent_start_idx = j + 1
                    break

            cand_t = max(0.0, float(closing_words[sent_start_idx].start) - 0.14)
            if (total_dur - cand_t) >= min_cta_tail_sec and cand_t >= 4.0:
                return round(cand_t, 3)

    # Fallback: place natural bird vocalization right before closing_shot
    if (total_dur - closing_start) >= min_cta_tail_sec and closing_start >= 4.0:
        return round(closing_start, 3)

    return round(max(4.0, total_dur - max(min_cta_tail_sec, 3.5)), 3)


def splice_silence_into_wav(
    src_wav_path: Path,
    dst_wav_path: Path,
    *,
    insert_at_sec: float,
    silence_duration_sec: float,
) -> float:
    """Insert exact digital silence into narration WAV at insert_at_sec (zero clicks via 15ms micro-fades)."""
    data, sr = sf.read(str(src_wav_path), dtype="float32", always_2d=True)
    n_samples, n_ch = data.shape
    cut_idx = max(0, min(n_samples, int(round(float(insert_at_sec) * sr))))
    sil_samples = max(0, int(round(float(silence_duration_sec) * sr)))

    pre = data[:cut_idx].copy()
    post = data[cut_idx:].copy()

    fade_n = min(int(round(0.015 * sr)), pre.shape[0], post.shape[0])
    if fade_n > 4:
        ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
        ramp_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        pre[-fade_n:] *= ramp_out
        post[:fade_n] *= ramp_in

    silence = np.zeros((sil_samples, n_ch), dtype=np.float32)
    combined = np.concatenate([pre, silence, post], axis=0)
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav_path), combined, int(sr), subtype="PCM_16")
    return round(combined.shape[0] / float(sr), 3)


def _to_stereo_sr(data: np.ndarray, src_sr: int, target_sr: int = 48000) -> np.ndarray:
    """Convert any mono/stereo float32 audio array to exact target_sr stereo."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.shape[1] == 1:
        arr = np.column_stack([arr[:, 0], arr[:, 0]])
    elif arr.shape[1] > 2:
        arr = arr[:, :2]

    if int(src_sr) != int(target_sr) and arr.shape[0] > 0:
        g = math.gcd(int(target_sr), int(src_sr))
        up = int(target_sr) // g
        down = int(src_sr) // g
        ch0 = resample_poly(arr[:, 0], up, down).astype(np.float32, copy=False)
        ch1 = resample_poly(arr[:, 1], up, down).astype(np.float32, copy=False)
        arr = np.column_stack([ch0, ch1])
    return np.ascontiguousarray(arr, dtype=np.float32)


def splice_vocalization_into_wav(
    src_narration_wav: Path,
    vocal_wav_path: Path,
    dst_wav_path: Path,
    *,
    insert_at_sec: float,
    vocal_duration_sec: Optional[float] = None,
    target_sr: int = 48000,
) -> float:
    """Sample-accurately splice pure natural bird vocalization between pre-narration and closing CTA (0% VO overlap)."""
    narr_raw, narr_sr = sf.read(str(src_narration_wav), dtype="float32", always_2d=True)
    vocal_raw, vocal_sr = sf.read(str(vocal_wav_path), dtype="float32", always_2d=True)

    narr = _to_stereo_sr(narr_raw, int(narr_sr), target_sr=target_sr)
    vocal = _to_stereo_sr(vocal_raw, int(vocal_sr), target_sr=target_sr)

    if vocal_duration_sec is not None and vocal_duration_sec > 0.5:
        want_n = int(round(float(vocal_duration_sec) * target_sr))
        if vocal.shape[0] > want_n:
            vocal = vocal[:want_n].copy()
        elif vocal.shape[0] < want_n:
            pad = np.zeros((want_n - vocal.shape[0], 2), dtype=np.float32)
            vocal = np.concatenate([vocal, pad], axis=0)

    cut_idx = max(0, min(narr.shape[0], int(round(float(insert_at_sec) * target_sr))))
    pre = narr[:cut_idx].copy()
    post = narr[cut_idx:].copy()

    # Apply 15ms micro-fades at boundaries so splice transitions are completely click-free
    fade_n = min(int(round(0.015 * target_sr)), pre.shape[0], post.shape[0])
    if fade_n > 4:
        ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
        ramp_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        pre[-fade_n:] *= ramp_out
        post[:fade_n] *= ramp_in

    combined = np.clip(np.concatenate([pre, vocal, post], axis=0), -0.99, 0.99)
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav_path), combined, int(target_sr), subtype="PCM_16")
    return round(combined.shape[0] / float(target_sr), 3)


def _parse_ass_time(ts: str) -> float:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})\.(\d{2})\s*$", ts or "")
    if not m:
        return 0.0
    h, mn, s, cs = (int(m.group(i)) for i in range(1, 5))
    return h * 3600.0 + mn * 60.0 + s + cs / 100.0


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(max(0.0, seconds) * 100)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def shift_ass_subtitles_for_vocalization(
    src_ass_path: Path,
    dst_ass_path: Path,
    *,
    insert_at_sec: float,
    vocal_duration_sec: float,
    species_name: str,
) -> Path:
    """Shift post-vocalization subtitles & CTA banner by +vocal_duration_sec and add subtle ♪ Natural Sound badge."""
    raw = src_ass_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    out_lines: list[str] = []

    font_name = "Ubuntu"
    for ln in lines:
        if ln.startswith("Style: Default,"):
            parts = ln.split(",")
            if len(parts) > 1 and parts[1].strip():
                font_name = parts[1].strip()
            break

    has_vocal_style = any(ln.startswith("Style: VocalBadge,") for ln in lines)
    vocal_style_line = (
        f"Style: VocalBadge,{font_name},44,&H00D4F500,&H00FFFFFF,&H000D0806,&HA00D0806,"
        f"-1,0,0,0,100,100,1.2,0,1,3.2,1.8,2,100,100,430,1"
    )

    split_t = float(insert_at_sec)
    shift = float(vocal_duration_sec)
    vocal_end = split_t + shift

    for ln in lines:
        if not has_vocal_style and ln.startswith("Style: CTA,"):
            out_lines.append(ln)
            out_lines.append(vocal_style_line)
            has_vocal_style = True
            continue

        if ln.startswith("Dialogue:"):
            parts = ln.split(",", 9)
            if len(parts) == 10:
                st = _parse_ass_time(parts[1])
                en = _parse_ass_time(parts[2])
                style = parts[3].strip()
                if style == "CTA":
                    # CTA banner MUST appear strictly AFTER the bird vocalization finishes
                    new_st = max(vocal_end + 0.05, st + shift)
                    new_en = max(new_st + 1.2, en + shift)
                    parts[1] = _format_ass_time(new_st)
                    parts[2] = _format_ass_time(new_en)
                elif st >= split_t - 0.08:
                    parts[1] = _format_ass_time(st + shift)
                    parts[2] = _format_ass_time(en + shift)
                elif en > split_t + 0.02:
                    # Clamp any trailing narration card right before vocalization begins
                    parts[2] = _format_ass_time(max(st + 0.12, split_t - 0.02))
                out_lines.append(",".join(parts))
                continue

        out_lines.append(ln)

    clean_species = (
        (species_name or "WILD BIRD")
        .replace("\\", "")
        .replace("{", "(")
        .replace("}", ")")
        .strip()
        .upper()
    )
    badge_st = split_t + 0.20
    badge_en = max(badge_st + 1.0, vocal_end - 0.20)
    out_lines.append(
        f"Dialogue: 1,{_format_ass_time(badge_st)},{_format_ass_time(badge_en)},"
        f"VocalBadge,,0,0,0,,{{\\fad(350,350)}}♪ NATURAL CALL · {clean_species}"
    )

    dst_ass_path.parent.mkdir(parents=True, exist_ok=True)
    dst_ass_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_ass_path


def carve_out_vocalization_span_from_clips(
    downloaded_clips: Sequence[Any],
    vocal_clip: Any,
    trim_start: float,
    duration: float,
    *,
    margin_sec: float = 0.5,
    min_keep_sec: float = 3.5,
) -> list[Any]:
    """Remove [trim_start - margin, trim_start + duration + margin] from normal clips so vocalization scene never repeats."""
    from app.youtube_scout import DownloadedClipSegment

    excl_start = float(trim_start) - float(margin_sec)
    excl_end = float(trim_start) + float(duration) + float(margin_sec)
    target_path = str(vocal_clip.file_path)

    remaining: list[Any] = []
    for clip in downloaded_clips:
        if str(clip.file_path) != target_path:
            remaining.append(clip)
            continue
        c_st = float(clip.local_start_sec)
        c_en = float(clip.local_end_sec)
        if c_en <= excl_start or c_st >= excl_end:
            remaining.append(clip)
            continue
        # Keep non-overlapping left portion if long enough
        if excl_start - c_st >= min_keep_sec:
            remaining.append(
                DownloadedClipSegment(
                    file_path=clip.file_path,
                    video_id=clip.video_id,
                    action_tag=clip.action_tag,
                    visual_quality_score=clip.visual_quality_score,
                    local_start_sec=round(c_st, 3),
                    local_end_sec=round(excl_start, 3),
                    source_start_sec=clip.source_start_sec,
                    source_end_sec=round(clip.source_start_sec + (excl_start - c_st), 3),
                    behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
                    has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
                    has_audio_track=bool(getattr(clip, "has_audio_track", False)),
                    scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
                )
            )
        # Keep non-overlapping right portion if long enough
        if c_en - excl_end >= min_keep_sec:
            shift = excl_end - c_st
            remaining.append(
                DownloadedClipSegment(
                    file_path=clip.file_path,
                    video_id=clip.video_id,
                    action_tag=clip.action_tag,
                    visual_quality_score=clip.visual_quality_score,
                    local_start_sec=round(excl_end, 3),
                    local_end_sec=round(c_en, 3),
                    source_start_sec=round(clip.source_start_sec + shift, 3),
                    source_end_sec=clip.source_end_sec,
                    behavior_highlights=tuple(getattr(clip, "behavior_highlights", ()) or ()),
                    has_bird_vocalization=bool(getattr(clip, "has_bird_vocalization", False)),
                    has_audio_track=bool(getattr(clip, "has_audio_track", False)),
                    scene_cluster_id=int(getattr(clip, "scene_cluster_id", -1)),
                )
            )
    return remaining


def split_aligned_segments_for_vocalization(
    aligned_segments: Sequence[Any],
    *,
    insert_at_sec: float,
    vocal_duration_sec: float,
    min_edge_seg_sec: float = 2.0,
) -> tuple[list[Any], float]:
    """Split aligned_segments cleanly at insert_at_sec so vocalization sits right before the closing CTA."""
    from app.subtitle_engine import AlignedSegment

    if not aligned_segments:
        return [], float(insert_at_sec)

    segs = [
        AlignedSegment(
            action_tag=s.action_tag,
            text=s.text,
            seg_start=float(s.seg_start),
            seg_end=float(s.seg_end),
        )
        for s in aligned_segments
    ]
    total_dur = max(s.seg_end for s in segs)
    split_t = max(min_edge_seg_sec, min(total_dur - min_edge_seg_sec, float(insert_at_sec)))
    v_dur = float(vocal_duration_sec)

    pre: list[AlignedSegment] = []
    post: list[AlignedSegment] = []

    for s in segs:
        if s.seg_end <= split_t + 0.02:
            pre.append(s)
        elif s.seg_start >= split_t - 0.02:
            post.append(
                AlignedSegment(
                    action_tag=s.action_tag,
                    text=s.text,
                    seg_start=round(s.seg_start + v_dur, 3),
                    seg_end=round(s.seg_end + v_dur, 3),
                )
            )
        else:
            # Segment straddles split_t
            left_dur = split_t - s.seg_start
            right_dur = s.seg_end - split_t
            if left_dur >= min_edge_seg_sec:
                pre.append(
                    AlignedSegment(
                        action_tag=s.action_tag,
                        text=s.text,
                        seg_start=round(s.seg_start, 3),
                        seg_end=round(split_t, 3),
                    )
                )
            elif pre:
                # Absorb tiny left sliver cleanly into previous segment so there is no <2s flash cut
                pre[-1] = AlignedSegment(
                    action_tag=pre[-1].action_tag,
                    text=pre[-1].text,
                    seg_start=pre[-1].seg_start,
                    seg_end=round(split_t, 3),
                )
            if right_dur >= min_edge_seg_sec:
                post.append(
                    AlignedSegment(
                        action_tag="closing_shot",
                        text=s.text,
                        seg_start=round(split_t + v_dur, 3),
                        seg_end=round(s.seg_end + v_dur, 3),
                    )
                )
            elif post:
                post[0] = AlignedSegment(
                    action_tag=post[0].action_tag,
                    text=post[0].text,
                    seg_start=round(split_t + v_dur, 3),
                    seg_end=post[0].seg_end,
                )

    vocal_seg = AlignedSegment(
        action_tag="bird_vocalization",
        text="",
        seg_start=round(split_t, 3),
        seg_end=round(split_t + v_dur, 3),
    )
    return [*pre, vocal_seg, *post], round(split_t, 3)
