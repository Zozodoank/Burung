"""Per-job Gemini API token usage & USD/IDR cost calculator (Vision, Script, TTS)."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any, Optional

DEFAULT_USD_TO_IDR: float = 16500.0

# Official Gemini API paid-tier reference rates (USD per 1,000,000 tokens).
# Can be overridden cleanly via config/settings.json -> "api_pricing".
DEFAULT_MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "cached_input": 0.03},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50, "cached_input": 0.025},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cached_input": 0.075},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75, "cached_input": 0.075},
    "gemini-3.7-flash": {"input": 0.75, "output": 3.75, "cached_input": 0.075},
    "gemini-3.5-flash": {"input": 0.75, "output": 3.75, "cached_input": 0.075},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50, "cached_input": 0.03},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40, "cached_input": 0.01},
    "qwen3.7-flash": {"input": 0.03, "output": 0.13, "cached_input": 0.006},
    "qwen/qwen3.7-flash": {"input": 0.03, "output": 0.13, "cached_input": 0.006},
    "gemma-4-31b-it": {"input": 0.20, "output": 0.40, "cached_input": 0.04},
    "gemma-4-26b-a4b-it": {"input": 0.13, "output": 0.40, "cached_input": 0.026},
    "nvidia/nemotron-3.5-super-vl": {"input": 0.15, "output": 0.50, "cached_input": 0.02},
    "gemini-3.8-flash-tts": {"input": 0.50, "output": 9.00, "audio_output": 9.00, "cached_input": 0.05},
    "gemini-3.8-flash-lite-tts": {"input": 0.50, "output": 6.00, "audio_output": 6.00, "cached_input": 0.05},
    "gemini-3.1-flash-tts-preview": {"input": 0.50, "output": 10.00, "audio_output": 10.00, "cached_input": 0.05},
    "gemini-2.5-flash-preview-tts": {"input": 0.50, "output": 10.00, "audio_output": 10.00, "cached_input": 0.05},
    "gemini-2.5-pro-preview-tts": {"input": 1.00, "output": 20.00, "audio_output": 20.00, "cached_input": 0.10},
}

DEFAULT_FALLBACK_RATES_PER_1M_USD: dict[str, float] = {
    "input": 0.50,
    "output": 3.00,
    "audio_output": 10.00,
    "cached_input": 0.05,
}


@dataclass
class APICallCost:
    stage: str
    model_id: str
    input_tokens: int
    cached_tokens: int
    text_output_tokens: int
    thoughts_tokens: int
    audio_output_tokens: int
    total_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    total_cost_idr: float
    estimated: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_tts_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return "tts" in low or "native-audio" in low


def _is_local_free_engine(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(tok in low for tok in ("kokoro", "edge-tts", "edge_tts", "local"))


def resolve_model_rates(
    model_id: str,
    pricing_config: Optional[dict[str, Any]] = None,
) -> dict[str, float]:
    """Resolve per-1M-token USD pricing for a Gemini model ID (exact, prefix, or fallback)."""
    if _is_local_free_engine(model_id):
        return {"input": 0.0, "output": 0.0, "audio_output": 0.0, "cached_input": 0.0}

    cfg_models = (
        pricing_config.get("models_per_1m_tokens_usd", {})
        if isinstance(pricing_config, dict)
        else {}
    )
    merged: dict[str, dict[str, float]] = dict(DEFAULT_MODEL_PRICING_PER_1M_USD)
    if isinstance(cfg_models, dict):
        for k, v in cfg_models.items():
            if isinstance(v, dict):
                merged[str(k).strip().lower()] = {
                    rk: float(rv) for rk, rv in v.items() if rv is not None
                }

    key = (model_id or "").strip().lower().removeprefix("models/").removeprefix("aivene/")
    raw = merged.get(key)
    if raw is None and "/" in key:
        raw = merged.get(key.split("/")[-1])
    if raw is None:
        # Match by longest known prefix (e.g. versioned snapshot suffix)
        for known_key in sorted(merged.keys(), key=len, reverse=True):
            if key.startswith(known_key):
                raw = merged[known_key]
                break

    fallback_cfg = (
        pricing_config.get("default_fallback_per_1m_usd", {})
        if isinstance(pricing_config, dict)
        else {}
    )
    base = dict(DEFAULT_FALLBACK_RATES_PER_1M_USD)
    if isinstance(fallback_cfg, dict):
        for rk, rv in fallback_cfg.items():
            if rv is not None:
                base[str(rk)] = float(rv)

    if raw is not None:
        inp = float(raw.get("input", base["input"]))
        out = float(raw.get("output", base["output"]))
        aud = float(raw.get("audio_output", out if _is_tts_model(key) else base["audio_output"]))
        cached = float(raw.get("cached_input", inp * 0.10))
        return {"input": inp, "output": out, "audio_output": aud, "cached_input": cached}

    return base


def extract_usage_tokens(
    response: Any,
    *,
    model_id: str,
    audio_duration_sec: float = 0.0,
) -> tuple[int, int, int, int, int, bool]:
    """Extract (input_tokens, cached_tokens, text_out, thoughts_out, audio_out, estimated) from Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        if _is_tts_model(model_id) and audio_duration_sec > 0:
            est_audio = max(1, int(round(audio_duration_sec * 25.0)))
            return 0, 0, 0, 0, est_audio, True
        return 0, 0, 0, 0, 0, True

    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
    thoughts_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
    cand_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

    audio_out = 0
    text_out = 0
    details = getattr(usage, "candidates_tokens_details", None) or []
    for item in details:
        modality = str(getattr(item, "modality", "") or "").upper()
        cnt = int(getattr(item, "token_count", 0) or 0)
        if cnt <= 0:
            continue
        if "AUDIO" in modality:
            audio_out += cnt
        else:
            text_out += cnt

    estimated = False
    if audio_out == 0 and text_out == 0:
        if _is_tts_model(model_id):
            if cand_tokens > 0:
                audio_out = cand_tokens
            elif audio_duration_sec > 0:
                audio_out = max(1, int(round(audio_duration_sec * 25.0)))
                estimated = True
        else:
            text_out = cand_tokens

    return input_tokens, cached_tokens, text_out, thoughts_tokens, audio_out, estimated


class JobCostTracker:
    """Thread-safe accumulator tracking every Gemini API call & USD/IDR cost within one job."""

    def __init__(self, pricing_config: Optional[dict[str, Any]] = None) -> None:
        self._lock = threading.Lock()
        self._pricing_config: dict[str, Any] = dict(pricing_config or {})
        self._usd_to_idr: float = float(
            self._pricing_config.get("usd_to_idr", DEFAULT_USD_TO_IDR) or DEFAULT_USD_TO_IDR
        )
        self._calls: list[APICallCost] = []

    @property
    def usd_to_idr(self) -> float:
        return self._usd_to_idr

    def record_tokens(
        self,
        *,
        stage: str,
        model_id: str,
        input_tokens: int,
        cached_tokens: int = 0,
        text_output_tokens: int = 0,
        thoughts_tokens: int = 0,
        audio_output_tokens: int = 0,
        estimated: bool = False,
        note: str = "",
    ) -> APICallCost:
        rates = resolve_model_rates(model_id, self._pricing_config)
        safe_cached = min(max(0, int(cached_tokens)), max(0, int(input_tokens)))
        non_cached_in = max(0, int(input_tokens) - safe_cached)
        text_out = max(0, int(text_output_tokens))
        thoughts = max(0, int(thoughts_tokens))
        audio_out = max(0, int(audio_output_tokens))

        in_cost = (
            (non_cached_in / 1_000_000.0) * rates["input"]
            + (safe_cached / 1_000_000.0) * rates["cached_input"]
        )
        out_cost = (
            ((text_out + thoughts) / 1_000_000.0) * rates["output"]
            + (audio_out / 1_000_000.0) * rates["audio_output"]
        )
        total_usd = in_cost + out_cost
        total_idr = total_usd * self._usd_to_idr
        total_tokens = int(input_tokens) + text_out + thoughts + audio_out

        entry = APICallCost(
            stage=stage.strip().lower(),
            model_id=model_id,
            input_tokens=int(input_tokens),
            cached_tokens=safe_cached,
            text_output_tokens=text_out,
            thoughts_tokens=thoughts,
            audio_output_tokens=audio_out,
            total_tokens=total_tokens,
            input_cost_usd=round(in_cost, 6),
            output_cost_usd=round(out_cost, 6),
            total_cost_usd=round(total_usd, 6),
            total_cost_idr=round(total_idr, 2),
            estimated=estimated,
            note=note,
        )
        with self._lock:
            self._calls.append(entry)
        return entry

    def record_response(
        self,
        *,
        stage: str,
        model_id: str,
        response: Any,
        audio_duration_sec: float = 0.0,
        note: str = "",
    ) -> APICallCost:
        in_tok, cached_tok, text_out, thoughts_out, audio_out, estimated = extract_usage_tokens(
            response,
            model_id=model_id,
            audio_duration_sec=audio_duration_sec,
        )
        return self.record_tokens(
            stage=stage,
            model_id=model_id,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            text_output_tokens=text_out,
            thoughts_tokens=thoughts_out,
            audio_output_tokens=audio_out,
            estimated=estimated,
            note=note,
        )

    def record_local_free(self, *, stage: str, engine: str, note: str = "Local engine ($0.00)") -> APICallCost:
        return self.record_tokens(
            stage=stage,
            model_id=engine,
            input_tokens=0,
            text_output_tokens=0,
            audio_output_tokens=0,
            estimated=False,
            note=note,
        )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            calls_snapshot = list(self._calls)

        by_stage: dict[str, dict[str, Any]] = {}
        total_usd = 0.0
        total_in = 0
        total_out = 0
        total_audio_out = 0
        total_thoughts = 0
        total_cached = 0
        any_estimated = False

        for c in calls_snapshot:
            total_usd += c.total_cost_usd
            total_in += c.input_tokens
            c_out = c.text_output_tokens + c.thoughts_tokens + c.audio_output_tokens
            total_out += c_out
            total_audio_out += c.audio_output_tokens
            total_thoughts += c.thoughts_tokens
            total_cached += c.cached_tokens
            any_estimated = any_estimated or c.estimated

            bucket = by_stage.setdefault(
                c.stage,
                {
                    "calls": 0,
                    "models": [],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "audio_output_tokens": 0,
                    "cost_usd": 0.0,
                    "cost_idr": 0.0,
                },
            )
            bucket["calls"] += 1
            if c.model_id not in bucket["models"]:
                bucket["models"].append(c.model_id)
            bucket["input_tokens"] += c.input_tokens
            bucket["output_tokens"] += c_out
            bucket["audio_output_tokens"] += c.audio_output_tokens
            bucket["cost_usd"] = round(bucket["cost_usd"] + c.total_cost_usd, 6)
            bucket["cost_idr"] = round(bucket["cost_usd"] * self._usd_to_idr, 2)

        total_usd_rounded = round(total_usd, 6)
        total_idr_rounded = round(total_usd * self._usd_to_idr, 2)

        return {
            "total_cost_usd": total_usd_rounded,
            "total_cost_idr": total_idr_rounded,
            "usd_to_idr": self._usd_to_idr,
            "total_api_calls": len(calls_snapshot),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_audio_output_tokens": total_audio_out,
            "total_thoughts_tokens": total_thoughts,
            "total_cached_tokens": total_cached,
            "total_tokens": total_in + total_out,
            "has_estimated_entries": any_estimated,
            "by_stage": by_stage,
            "calls": [c.to_dict() for c in calls_snapshot],
        }

    def format_summary_line(self) -> str:
        s = self.summary()
        parts: list[str] = []
        for stage_key in ("vision", "script", "tts"):
            st = s["by_stage"].get(stage_key)
            if st:
                parts.append(f"{stage_key.capitalize()}: ${st['cost_usd']:.5f} ({st['calls']}x)")
        stage_str = " | ".join(parts) if parts else "no API calls"
        return (
            f"${s['total_cost_usd']:.5f} (~Rp {int(round(s['total_cost_idr'])):,}) | "
            f"{stage_str} | Tokens: {s['total_input_tokens']:,} in / {s['total_output_tokens']:,} out"
        )
