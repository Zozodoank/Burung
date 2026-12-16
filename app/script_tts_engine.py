"""6-segment documentary scriptwriter (Script Pool) + 1-Call Gemini TTS & Local Kokoro/Edge Fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np
import soundfile as sf
from google import genai
from google.genai import types

from app import MODELS_DIR, resolve_binary_or_name, run_tracked_subprocess, safe_cleanup
from app.db import DatabaseManager
from app.quota_guard import (
    FALLBACK_AUTO_LOCAL,
    GlobalAutoStopError,
    QuotaGuard,
    TTSLocalFallbackRequired,
)
from app.vision_judge import ACTION_TAGS

DEFAULT_KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
DEFAULT_KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

GEMINI_TTS_STYLE_INSTRUCTION = (
    "Calm, warm, resonant wildlife documentary narrator. "
    "Unhurried storytelling pace around 118 words per minute with clear articulation "
    "and distinct natural pauses between paragraphs."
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

    def _build_script_prompt(self, species: dict[str, Any]) -> str:
        acts_spec = "\n".join(
            f"  {i + 1}. {tag}" for i, tag in enumerate(ACTION_TAGS)
        )
        return (
            f"You are a master wildlife documentary writer crafting an intimate, slow, warm "
            f"BBC Earth / David Attenborough style English narration for a 9:16 vertical mini-documentary.\n"
            f"Species: {species['common_name']} ({species['scientific_name']}, category: {species['category']}).\n\n"
            f"REQUIREMENTS:\n"
            f"- Language: English, evocative, biologically accurate, calm and warm storytelling tone.\n"
            f"- Total word count across all 6 segments MUST be strictly between 145 and 165 words "
            f"(~75 to 85 seconds spoken at 115-125 words per minute).\n"
            f"- Exactly 6 ordered segments, each 20 to 32 words, matching these exact action_tags in order:\n"
            f"{acts_spec}\n"
            f"- Do NOT include stage directions, brackets, bullet markers, or speaker labels in segment text.\n"
            f"- Also provide:\n"
            f"  * title: compelling, natural YouTube Shorts documentary title (under 75 chars, no clickbait caps)\n"
            f"  * description: 2-3 vivid biological sentences followed by exactly 5 relevant hashtags\n\n"
            f"Return STRICT JSON with exact keys:\n"
            f'{{\n'
            f'  "title": "...",\n'
            f'  "description": "...",\n'
            f'  "segments": [\n'
            f'    {{"action_tag": "hook_behavior", "text": "..."}},\n'
            f'    {{"action_tag": "habitat_life", "text": "..."}},\n'
            f'    {{"action_tag": "physical_detail", "text": "..."}},\n'
            f'    {{"action_tag": "social_courtship", "text": "..."}},\n'
            f'    {{"action_tag": "foraging_ecology", "text": "..."}},\n'
            f'    {{"action_tag": "closing_shot", "text": "..."}}\n'
            f'  ]\n'
            f'}}'
        )

    async def generate_script(
        self,
        species: dict[str, Any],
        *,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
    ) -> DocumentaryScript:
        """Generate a biologically accurate 6-segment slow documentary script via Script Pool."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        prompt = self._build_script_prompt(species)
        client = genai.Client(api_key=api_key)

        def _call(model_id: str) -> dict[str, Any]:
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.72,
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise ValueError("Empty JSON response from Gemini Scriptwriter")
            return json.loads(raw_text)

        payload, model_used = await self.quota_guard.execute_with_routing(
            "script",
            _call,
            cancel_event=cancel_event,
            on_cooldown_wait=on_cooldown_wait,
        )

        title = str(payload.get("title") or f"The Secret Life of the {species['common_name']}").strip()
        description = str(payload.get("description") or "").strip()
        raw_segments = payload.get("segments") or []

        by_tag: dict[str, str] = {}
        ordered_texts: list[str] = []
        if isinstance(raw_segments, list):
            for seg in raw_segments:
                if not isinstance(seg, dict):
                    continue
                txt = _clean_narration_text(seg.get("text", ""))
                tag = str(seg.get("action_tag", "")).strip().lower()
                if txt:
                    ordered_texts.append(txt)
                    if tag in ACTION_TAGS and tag not in by_tag:
                        by_tag[tag] = txt

        segments: list[ScriptSegment] = []
        for idx, expected_tag in enumerate(ACTION_TAGS):
            text = by_tag.get(expected_tag)
            if not text and idx < len(ordered_texts):
                text = ordered_texts[idx]
            if not text:
                raise ValueError(
                    f"Scriptwriter returned fewer than 6 valid segments (missing '{expected_tag}')"
                )
            segments.append(ScriptSegment(action_tag=expected_tag, text=text))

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
            f"Generated 6-segment script via {model_used} ({total_words} words): \"{title}\"",
        )

        return DocumentaryScript(
            title=title,
            description=description,
            hashtags=hashtags,
            segments=segments,
            script_model_used=model_used,
            total_words=total_words,
        )

    async def synthesize_master_narration(
        self,
        script: DocumentaryScript,
        job_dir: Path,
        *,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
    ) -> NarrationResult:
        """Synthesize narration via Tier 1 Gemini 1-Call TTS -> Tier 2 Kokoro -> Tier 3 Edge-TTS -> -14 LUFS."""
        raw_wav = job_dir / "narration_raw.wav"
        master_wav = job_dir / "narration_master.wav"
        tts_engine_used: Optional[str] = None

        # Tier 1: Gemini 1-Call TTS (all 6 paragraphs in a single request)
        should_try_gemini = not (
            self.quota_guard.tts_fallback_mode == FALLBACK_AUTO_LOCAL
            and self.quota_guard.is_tts_pool_exhausted()
        )
        if should_try_gemini:
            try:
                tts_engine_used = await self._synthesize_gemini_1call(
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
                if self.quota_guard.tts_fallback_mode != FALLBACK_AUTO_LOCAL:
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

        # Tier 2 & Tier 3: Local Offline/Fallback TTS (Kokoro-82M ONNX -> Edge-TTS)
        if tts_engine_used is None:
            if self.quota_guard.tts_fallback_mode != FALLBACK_AUTO_LOCAL:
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
    ) -> str:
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
            http_options=types.HttpOptions(api_version="v1beta"),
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

        def _call(model_id: str) -> tuple[bytes, str]:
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
                    return extracted
            except Exception as first_exc:
                err_txt = str(first_exc).lower()
                if "speechconfig" in err_txt and "cannot find field" in err_txt:
                    # Retry via v1alpha for preview/newer Gemini TTS models requiring v1alpha schema
                    client_v1alpha = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(api_version="v1alpha"),
                    )
                    response = client_v1alpha.models.generate_content(
                        model=model_id,
                        contents=tts_prompt,
                        config=gen_config,
                    )
                    extracted = _extract_audio_from_response(response)
                    if extracted is not None:
                        return extracted
                raise
            raise ValueError("Gemini TTS response contained no inline audio bytes")

        (audio_bytes, mime_type), model_used = await self.quota_guard.execute_with_routing(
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
        return model_used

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
        """Download a model file atomically via .part file into assets/models/ using httpx/certifi TLS."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_suffix(dest.suffix + ".part")
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=30.0)
        headers = {"User-Agent": "AvianAutoStudio/2.2 (Ubuntu Linux)"}
        try:
            with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with part_path.open("wb") as out_fh:
                    for chunk in resp.iter_bytes(chunk_size=262144):
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("Model download cancelled")
                        if chunk:
                            out_fh.write(chunk)
            os.replace(part_path, dest)
        except Exception:
            safe_cleanup(part_path)
            raise

    def _ensure_kokoro_models(self, cancel_event: Optional[asyncio.Event] = None) -> tuple[Path, Path]:
        """Ensure kokoro-v1.0.onnx and voices-v1.0.bin are cached in assets/models/."""
        model_path = MODELS_DIR / "kokoro-v1.0.onnx"
        voices_path = MODELS_DIR / "voices-v1.0.bin"
        tts_cfg = self.quota_guard.tts_config

        if not model_path.exists() or model_path.stat().st_size < 1_000_000:
            url = str(tts_cfg.get("kokoro_model_url") or DEFAULT_KOKORO_MODEL_URL)
            self.db.add_log("INFO", "TTS", f"Downloading Kokoro-82M ONNX model to {model_path}...")
            self._download_file_atomic(url, model_path, cancel_event=cancel_event)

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
        voice = str(tts_cfg.get("kokoro_voice", "bm_george"))
        fallback_voice = str(tts_cfg.get("kokoro_fallback_voice", "am_michael"))
        speed = float(tts_cfg.get("kokoro_speed", 0.86))

        def _voice_lang(v: str) -> str:
            return "en-gb" if v.lower().startswith(("bm_", "bf_")) else "en-us"

        def _run_kokoro() -> None:
            kokoro = self._get_kokoro_engine(cancel_event=cancel_event)
            chosen_voice = voice
            try:
                if hasattr(kokoro, "get_voices"):
                    voice_names = list(kokoro.get_voices())
                else:
                    avail = getattr(kokoro, "voices", None)
                    voice_names = list(avail.keys()) if hasattr(avail, "keys") else (list(avail) if avail is not None else [])
                if voice_names and chosen_voice not in voice_names:
                    chosen_voice = fallback_voice if fallback_voice in voice_names else voice_names[0]
            except Exception:
                pass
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
        return "kokoro-82m"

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
