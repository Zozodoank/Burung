"""Local faster-whisper word-level transcription, 6-segment Audio-First aligner, & .ass generator."""

from __future__ import annotations

import asyncio
import difflib
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app import resolve_binary_or_name, run_tracked_subprocess
from app.db import DatabaseManager
from app.fonts import select_subtitle_font
from app.script_tts_engine import ScriptSegment


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


@dataclass
class AlignedSegment:
    action_tag: str
    text: str
    seg_start: float
    seg_end: float

    @property
    def seg_duration(self) -> float:
        return max(0.0, self.seg_end - self.seg_start)


@dataclass
class SubtitleBuildResult:
    ass_path: Path
    aligned_segments: list[AlignedSegment]
    words: list[WordTiming]
    whisper_device: str
    trimmed_duration_sec: float = 0.0


def _normalize_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (word or "").lower())


def detect_accidental_tts_preamble_end(
    segments: Sequence[ScriptSegment],
    words: Sequence[WordTiming],
) -> float:
    """Return trim offset in seconds if TTS accidentally spoke prompt preamble before segment 1."""
    if not segments or not words:
        return 0.0

    first_seg_tokens = [_normalize_token(w) for w in segments[0].text.split()]
    first_seg_tokens = [t for t in first_seg_tokens if t]
    if len(first_seg_tokens) < 4:
        return 0.0

    whisper_tokens: list[str] = []
    whisper_words: list[WordTiming] = []
    for wt in words:
        nt = _normalize_token(wt.word)
        if nt:
            whisper_tokens.append(nt)
            whisper_words.append(wt)

    if len(whisper_tokens) < 10:
        return 0.0

    matcher = difflib.SequenceMatcher(None, first_seg_tokens, whisper_tokens, autojunk=False)
    matched_w_indices: list[int] = []
    for block in matcher.get_matching_blocks():
        if block.size >= 2:
            for offset in range(block.size):
                matched_w_indices.append(block.b + offset)

    if not matched_w_indices:
        return 0.0

    first_match_idx = min(matched_w_indices)
    first_match_start = whisper_words[first_match_idx].start
    # Trigger trim ONLY when >=5 stray words AND >=2.5s precede the first real script match
    if first_match_idx >= 5 and first_match_start >= 2.5:
        return max(0.0, round(first_match_start - 0.15, 3))
    return 0.0
def align_segments_to_words(
    segments: Sequence[ScriptSegment],
    words: Sequence[WordTiming],
    total_audio_duration: float,
) -> list[AlignedSegment]:
    """Sequentially align Whisper word timestamps to the 6 script segments with proportional fallback."""
    if not segments:
        return []

    total_dur = max(1.0, float(total_audio_duration))

    # Build normalized script token stream and remember each segment's token span
    script_tokens: list[str] = []
    seg_token_spans: list[tuple[int, int]] = []
    seg_word_counts: list[int] = []

    for seg in segments:
        toks = [_normalize_token(w) for w in seg.text.split()]
        toks = [t for t in toks if t]
        start_idx = len(script_tokens)
        script_tokens.extend(toks)
        end_idx = len(script_tokens)
        seg_token_spans.append((start_idx, end_idx))
        seg_word_counts.append(max(1, len(toks)))

    # Map Whisper word timings to normalized tokens
    whisper_tokens: list[str] = []
    whisper_token_words: list[WordTiming] = []
    for wt in words:
        nt = _normalize_token(wt.word)
        if nt:
            whisper_tokens.append(nt)
            whisper_token_words.append(wt)

    # Pure proportional fallback if Whisper yielded no usable tokens
    if not whisper_tokens or not script_tokens:
        return _proportional_segments(segments, seg_word_counts, total_dur)

    # SequenceMatcher aligns script_tokens -> whisper_tokens monotonically even with minor splits/typos
    matcher = difflib.SequenceMatcher(None, script_tokens, whisper_tokens, autojunk=False)
    script_to_whisper: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            script_to_whisper[block.a + offset] = block.b + offset

    # Determine raw [first_word_start, last_word_end] anchor for each segment
    raw_spans: list[Optional[tuple[float, float]]] = []
    for s_start, s_end in seg_token_spans:
        matched_w_indices = [
            script_to_whisper[idx]
            for idx in range(s_start, s_end)
            if idx in script_to_whisper
        ]
        if matched_w_indices:
            w_first = whisper_token_words[min(matched_w_indices)]
            w_last = whisper_token_words[max(matched_w_indices)]
            raw_spans.append((max(0.0, w_first.start), min(total_dur, w_last.end)))
        else:
            raw_spans.append(None)

    # Compute exact monotonic boundary timestamps: boundaries[0]=0.0 ... boundaries[N]=total_dur
    n = len(segments)
    boundaries: list[Optional[float]] = [None] * (n + 1)
    boundaries[0] = 0.0
    boundaries[n] = total_dur

    for i in range(1, n):
        left_span = raw_spans[i - 1]
        right_span = raw_spans[i]
        if left_span is not None and right_span is not None:
            # Place cut right in the natural breath pause midpoint between segments
            mid = (left_span[1] + right_span[0]) / 2.0
            boundaries[i] = max(0.0, min(total_dur, mid))
        elif right_span is not None:
            boundaries[i] = max(0.0, min(total_dur, right_span[0] - 0.15))
        elif left_span is not None:
            boundaries[i] = max(0.0, min(total_dur, left_span[1] + 0.15))

    # Fill any missing or non-monotonic internal boundaries via word-count proportional interpolation
    # First clear any non-monotonic outliers so interpolation produces strictly increasing times
    last_valid_time = 0.0
    for i in range(1, n):
        val = boundaries[i]
        if val is not None and val > last_valid_time + 1.0 and val < total_dur - 1.0 * (n - i):
            last_valid_time = val
        else:
            boundaries[i] = None

    # Interpolate gaps between consecutive non-None anchors using segment word counts
    i = 0
    while i < n:
        if boundaries[i] is not None:
            j = i + 1
            while j <= n and boundaries[j] is None:
                j += 1
            if j <= n and j > i + 1:
                t_start = float(boundaries[i])
                t_end = float(boundaries[j])
                gap_words = sum(seg_word_counts[i:j])
                acc = 0
                for k in range(i + 1, j):
                    acc += seg_word_counts[k - 1]
                    boundaries[k] = t_start + (t_end - t_start) * (acc / max(1, gap_words))
            i = j
        else:
            i += 1

    # Final monotonic safety enforcement
    final_bounds: list[float] = [float(b if b is not None else 0.0) for b in boundaries]
    final_bounds[0] = 0.0
    final_bounds[-1] = total_dur
    for i in range(1, n):
        min_t = final_bounds[i - 1] + 1.5
        max_t = total_dur - 1.5 * (n - i)
        if min_t <= max_t:
            final_bounds[i] = max(min_t, min(max_t, final_bounds[i]))
        else:
            final_bounds[i] = final_bounds[i - 1] + (total_dur - final_bounds[i - 1]) / (n - i + 1)

    aligned: list[AlignedSegment] = []
    for idx, seg in enumerate(segments):
        aligned.append(
            AlignedSegment(
                action_tag=seg.action_tag,
                text=seg.text,
                seg_start=round(final_bounds[idx], 3),
                seg_end=round(final_bounds[idx + 1], 3),
            )
        )
    return aligned


def _proportional_segments(
    segments: Sequence[ScriptSegment],
    word_counts: Sequence[int],
    total_dur: float,
) -> list[AlignedSegment]:
    total_words = max(1, sum(word_counts))
    cursor = 0.0
    aligned: list[AlignedSegment] = []
    for idx, (seg, wc) in enumerate(zip(segments, word_counts)):
        if idx == len(segments) - 1:
            end_t = total_dur
        else:
            end_t = cursor + total_dur * (wc / total_words)
        aligned.append(
            AlignedSegment(
                action_tag=seg.action_tag,
                text=seg.text,
                seg_start=round(cursor, 3),
                seg_end=round(end_t, 3),
            )
        )
        cursor = end_t
    return aligned


def group_words_into_phrases(
    words: Sequence[WordTiming],
    min_words: int = 3,
    max_words: int = 5,
) -> list[tuple[float, float, str]]:
    """Group Whisper words into clean 3-5 word subtitle cards respecting punctuation & pauses."""
    phrases: list[tuple[float, float, str]] = []
    buf: list[WordTiming] = []

    def _flush() -> None:
        if not buf:
            return
        start = max(0.0, buf[0].start)
        end = max(start + 0.18, buf[-1].end)
        text = " ".join(w.word.strip() for w in buf if w.word.strip())
        if text:
            phrases.append((start, end, text))
        buf.clear()

    for idx, wt in enumerate(words):
        token = wt.word.strip()
        if not token:
            continue
        if buf:
            gap = wt.start - buf[-1].end
            if gap >= 0.45 and len(buf) >= min_words:
                _flush()
        buf.append(wt)

        ends_sentence = token.endswith((".", "!", "?"))
        ends_clause = token.endswith((",", ";", ":", "—"))
        remaining_words = len(words) - idx - 1

        if len(buf) >= max_words:
            _flush()
        elif ends_sentence and len(buf) >= 2:
            _flush()
        elif ends_clause and len(buf) >= min_words and remaining_words >= 2:
            _flush()

    _flush()

    # Prevent tiny 1-2 word orphan trailing phrase by merging with previous if <= 5 words total
    if len(phrases) >= 2:
        last_start, last_end, last_text = phrases[-1]
        prev_start, prev_end, prev_text = phrases[-2]
        if len(last_text.split()) <= 2 and len(prev_text.split()) + len(last_text.split()) <= 5:
            phrases[-2] = (prev_start, last_end, f"{prev_text} {last_text}")
            phrases.pop()

    # Eliminate timestamp overlaps between consecutive subtitle events
    cleaned: list[tuple[float, float, str]] = []
    for i, (st, en, txt) in enumerate(phrases):
        if i + 1 < len(phrases):
            next_st = phrases[i + 1][0]
            if en > next_st - 0.02:
                en = max(st + 0.12, next_st - 0.02)
        cleaned.append((st, en, txt))

    return cleaned


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
        .strip()
    )


def _select_subtitle_font() -> tuple[str, int]:
    """Select an installed fontconfig sans-serif family for libass (.ass) subtitles on Ubuntu 22-26."""
    return select_subtitle_font()


# Backwards-compatible alias
_select_windows_subtitle_font = _select_subtitle_font


DEFAULT_SUBTITLE_FONT_SIZE: int = 64


def generate_ass_subtitles(
    words: Sequence[WordTiming],
    output_ass_path: Path,
    *,
    fallback_segments: Optional[Sequence[AlignedSegment]] = None,
    font_size: int = DEFAULT_SUBTITLE_FONT_SIZE,
    video_hook: str = "",
    cta_overlay: str = "",
    total_audio_duration: Optional[float] = None,
) -> Path:
    """Write clean 1440x2560 .ass subtitles (enlarged slightly at fixed MarginV=430) + dynamic hook & CTA."""
    output_ass_path = Path(output_ass_path)
    output_ass_path.parent.mkdir(parents=True, exist_ok=True)

    phrases = group_words_into_phrases(words, min_words=3, max_words=5)
    if not phrases and fallback_segments:
        # Synthesize clean 4-word cards proportionally if Whisper produced zero word timestamps
        for seg in fallback_segments:
            tokens = seg.text.split()
            if not tokens:
                continue
            chunks = [" ".join(tokens[i : i + 4]) for i in range(0, len(tokens), 4)]
            step = seg.seg_duration / max(1, len(chunks))
            for idx, chunk in enumerate(chunks):
                st = seg.seg_start + idx * step
                en = seg.seg_start + (idx + 1) * step - 0.03
                phrases.append((st, max(st + 0.2, en), chunk))

    font_name, bold_flag = _select_subtitle_font()
    safe_font_size = max(44, min(92, int(font_size or DEFAULT_SUBTITLE_FONT_SIZE)))

    # Keep exact subtitle position (Alignment=2, MarginL=110, MarginR=110, MarginV=430) unchanged
    # HookBanner renders in upper safe zone (Alignment=8, MarginV=290) for first ~3.5s
    # CTA renders neatly below main subtitles (Alignment=2, MarginV=295) during final ~5.5s
    header = f"""[Script Info]
Title: AvianAutoStudio Documentary Subtitles
ScriptType: v4.00+
PlayResX: 1440
PlayResY: 2560
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{safe_font_size},&H00F5F5F5,&H0000F5D4,&H00000000,&H80000000,{bold_flag},0,0,0,100,100,0.4,0,1,3.0,1.8,2,110,110,430,1
Style: HookBanner,{font_name},52,&H00D4F500,&H00FFFFFF,&H000D0806,&HA00D0806,-1,0,0,0,100,100,1.0,0,1,3.5,2.0,8,100,100,290,1
Style: CTA,{font_name},42,&H0000D4FF,&H00FFFFFF,&H000D0806,&HA00D0806,-1,0,0,0,100,100,0.8,0,1,3.0,1.8,2,90,90,295,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    # Resolve video duration for hook/CTA timing windows
    inferred_dur = float(total_audio_duration or 0.0)
    if inferred_dur <= 0.0:
        if fallback_segments:
            inferred_dur = max(s.seg_end for s in fallback_segments)
        elif phrases:
            inferred_dur = max(en for _, en, _ in phrases)

    clean_hook = _escape_ass_text(video_hook).upper()
    if clean_hook and (inferred_dur <= 0.0 or inferred_dur >= 4.0):
        hook_end = min(3.75, inferred_dur - 0.5) if inferred_dur > 4.0 else 3.65
        lines.append(
            f"Dialogue: 1,{_format_ass_time(0.15)},{_format_ass_time(hook_end)},HookBanner,,0,0,0,,{{\\fad(250,450)}}{clean_hook}\n"
        )

    for st, en, text in phrases:
        lines.append(
            f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Default,,0,0,0,,{_escape_ass_text(text)}\n"
        )

    clean_cta = _escape_ass_text(cta_overlay).upper()
    if clean_cta and inferred_dur >= 8.0:
        cta_end = max(0.5, inferred_dur - 0.25)
        # Anchor CTA to closing_shot tail (~last 5.8s)
        closing_start = (
            fallback_segments[-1].seg_start
            if fallback_segments and len(fallback_segments) >= 2
            else max(0.0, cta_end - 5.8)
        )
        cta_start = max(closing_start, cta_end - 5.8)
        if cta_end - cta_start >= 1.5:
            lines.append(
                f"Dialogue: 1,{_format_ass_time(cta_start)},{_format_ass_time(cta_end)},CTA,,0,0,0,,{{\\fad(400,400)}}♥  {clean_cta}\n"
            )

    output_ass_path.write_text("".join(lines), encoding="utf-8")
    return output_ass_path


class SubtitleEngine:
    """Local faster-whisper transcription engine with Audio-First 6-segment aligner."""

    def __init__(
        self,
        db: DatabaseManager,
        font_size: int = DEFAULT_SUBTITLE_FONT_SIZE,
        model_name: str = "base.en",
    ) -> None:
        self.db = db
        self.font_size = int(font_size or DEFAULT_SUBTITLE_FONT_SIZE)
        self.default_model_name = (model_name or "base.en").strip() or "base.en"
        self._model_lock = threading.Lock()
        self._model: Any = None
        self._device_label: str = "cpu/int8"

    def _create_cpu_whisper_model(self, whisper_model_cls: Any, model_name: str) -> tuple[Any, str]:
        cpu_threads_raw = os.getenv("WHISPER_CPU_THREADS", "").strip()
        threads = (
            int(cpu_threads_raw)
            if (cpu_threads_raw.isdigit() and int(cpu_threads_raw) > 0)
            else max(2, os.cpu_count() or 2)
        )
        kwargs: dict[str, Any] = {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": threads,
            "num_workers": 1,
        }
        model = whisper_model_cls(model_name, **kwargs)
        label = f"{model_name} (cpu/int8, threads={threads})"
        return model, label

    def _load_whisper_model(self, *, force_cpu: bool = False) -> tuple[Any, str]:
        with self._model_lock:
            if self._model is not None and not (force_cpu and "cuda" in self._device_label):
                return self._model, self._device_label

            # Prevent huggingface_hub hf_xet silent stalls on Linux/ISP connections
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            try:
                from faster_whisper import WhisperModel
            except (OSError, FileNotFoundError, ImportError) as exc:
                err_low = str(exc).lower()
                if "libgomp" in err_low or "cannot open shared object file" in err_low:
                    raise RuntimeError(
                        "faster-whisper/ctranslate2 failed to load a required Linux shared library. "
                        "Run ./install_ubuntu.sh or: sudo apt install libgomp1"
                    ) from exc
                raise

            model_name = os.getenv("WHISPER_MODEL", "").strip() or self.default_model_name
            device_pref = os.getenv("WHISPER_DEVICE", "auto").strip().lower() or "auto"
            use_cuda = False
            if not force_cpu and device_pref != "cpu":
                try:
                    import ctranslate2

                    use_cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    use_cuda = False

            if use_cuda:
                try:
                    self._model = WhisperModel(model_name, device="cuda", compute_type="float16")
                    self._device_label = f"{model_name} (cuda/float16)"
                    self.db.add_log("INFO", "WHISPER", f"Loaded faster-whisper {self._device_label}.")
                    return self._model, self._device_label
                except Exception as exc:
                    self.db.add_log(
                        "WARNING",
                        "WHISPER",
                        f"CUDA init failed ({str(exc)[:100]}); falling back to CPU/int8.",
                    )

            self._model, self._device_label = self._create_cpu_whisper_model(WhisperModel, model_name)
            self.db.add_log("INFO", "WHISPER", f"Loaded faster-whisper {self._device_label}.")
            return self._model, self._device_label

    @staticmethod
    def _is_cuda_runtime_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "cudnn",
                "cublas",
                "libcudnn",
                "libcublas",
                "libcuda",
                "cuda",
                "out of memory",
                "cublas_status",
            )
        )

    @staticmethod
    def _load_whisper_audio_input(master_wav_path: Path) -> Any:
        """Decode WAV to 16kHz mono float32 ndarray via soundfile+scipy (immune to PyAV 19+ API breaks)."""
        try:
            data, sr = sf.read(str(master_wav_path), dtype="float32", always_2d=True)
            if data.size == 0 or sr <= 0:
                return str(master_wav_path)
            mono = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0]
            target_sr = 16000
            if int(sr) != target_sr:
                g = math.gcd(target_sr, int(sr))
                mono = resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32, copy=False)
            return np.ascontiguousarray(mono, dtype=np.float32)
        except Exception:
            return str(master_wav_path)

    async def transcribe_and_align(
        self,
        *,
        master_wav_path: Path,
        total_audio_duration: float,
        script_segments: Sequence[ScriptSegment],
        output_ass_path: Path,
        video_hook: str = "",
        cta_overlay: str = "",
        cancel_event: Optional[asyncio.Event] = None,
    ) -> SubtitleBuildResult:
        """Run local faster-whisper word-level transcription, align 6 segments, and build .ass."""
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Whisper alignment cancelled")

        self.db.add_log(
            "INFO",
            "WHISPER",
            f"Transcribing master narration ({total_audio_duration:.2f}s) for word timestamps...",
        )

        def _run_model_transcribe(model: Any, audio_input: Any) -> list[WordTiming]:
            segments_iter, _ = model.transcribe(
                audio_input,
                language="en",
                word_timestamps=True,
                vad_filter=False,
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
            )
            extracted: list[WordTiming] = []
            for seg in segments_iter:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Whisper transcription cancelled")
                if seg.words:
                    for w in seg.words:
                        txt = (w.word or "").strip()
                        if txt:
                            extracted.append(
                                WordTiming(
                                    word=txt,
                                    start=float(w.start),
                                    end=float(w.end),
                                )
                            )
            return extracted

        def _transcribe_sync() -> tuple[list[WordTiming], str]:
            model, device_label = self._load_whisper_model()
            audio_input = self._load_whisper_audio_input(master_wav_path)
            try:
                return _run_model_transcribe(model, audio_input), device_label
            except Exception as exc:
                if "cuda" in device_label and self._is_cuda_runtime_error(exc):
                    self.db.add_log(
                        "WARNING",
                        "WHISPER",
                        f"CUDA transcribe failed ({str(exc)[:140]}); switching faster-whisper to CPU/int8.",
                    )
                    cpu_model, cpu_label = self._load_whisper_model(force_cpu=True)
                    return _run_model_transcribe(cpu_model, audio_input), cpu_label
                raise

        try:
            words, device_label = await asyncio.to_thread(_transcribe_sync)
        except RuntimeError:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Whisper transcription cancelled")
            raise
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Whisper transcription cancelled")

        effective_duration = float(total_audio_duration)
        preamble_trim = detect_accidental_tts_preamble_end(script_segments, words)
        if preamble_trim > 0.0 and preamble_trim < effective_duration - 10.0:
            trimmed_tmp = master_wav_path.with_name(f"{master_wav_path.stem}_trimmed.wav")
            rc, _, stderr = await run_tracked_subprocess(
                [
                    resolve_binary_or_name("ffmpeg"),
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{preamble_trim:.3f}",
                    "-i",
                    str(master_wav_path),
                    "-c:a",
                    "pcm_s16le",
                    str(trimmed_tmp),
                ],
                timeout=30.0,
                cancel_event=cancel_event,
            )
            if rc == 0 and trimmed_tmp.exists() and trimmed_tmp.stat().st_size > 10_000:
                os.replace(trimmed_tmp, master_wav_path)
                effective_duration = round(effective_duration - preamble_trim, 3)
                words = [
                    WordTiming(
                        word=w.word,
                        start=round(max(0.0, w.start - preamble_trim), 3),
                        end=round(max(0.0, w.end - preamble_trim), 3),
                    )
                    for w in words
                    if w.end > preamble_trim + 0.05
                ]
                self.db.add_log(
                    "WARNING",
                    "WHISPER",
                    f"Auto-trimmed {preamble_trim:.2f}s of accidental TTS prompt preamble -> clean narration is {effective_duration:.2f}s.",
                )

        aligned = align_segments_to_words(
            segments=script_segments,
            words=words,
            total_audio_duration=effective_duration,
        )
        ass_path = await asyncio.to_thread(
            generate_ass_subtitles,
            words,
            output_ass_path,
            fallback_segments=aligned,
            font_size=self.font_size,
            video_hook=video_hook,
            cta_overlay=cta_overlay,
            total_audio_duration=effective_duration,
        )

        summary = ", ".join(f"{a.action_tag}={a.seg_duration:.1f}s" for a in aligned)
        self.db.add_log(
            "INFO",
            "WHISPER",
            f"Aligned {len(words)} words across 6 segments ({summary}) -> {ass_path.name}.",
        )

        return SubtitleBuildResult(
            ass_path=ass_path,
            aligned_segments=aligned,
            words=words,
            whisper_device=device_label,
            trimmed_duration_sec=effective_duration,
        )
