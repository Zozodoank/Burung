"""OpenAI-compatible multimodal fallback client for Aivene (https://api.aivene.com/v1).

Activated ONLY when Google Gemini Free Tier daily quota is exhausted so jobs finish seamlessly
via Hybrid routing (qwen3.7-flash for bulk vision/script/expansion, gemini-3.1-flash-lite for
precision box_2d bird-face framing and final shot gate).
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import httpx

DEFAULT_AIVENE_BASE_URL = "https://api.aivene.com/v1"
AIVENE_PLACEHOLDER_KEY = "your_aivene_api_key_here"


class AiveneAuthOrBillingError(RuntimeError):
    """Raised on HTTP 401/402/403 from Aivene (invalid key, unauthorized, or depleted prepaid credits)."""


class AiveneTransientError(RuntimeError):
    """Raised on transient Aivene HTTP 429/5xx/timeout/network failures."""


@dataclass
class _AiveneUsageMetadata:
    """Drop-in usage_metadata adapter compatible with JobCostTracker.extract_usage_tokens()."""

    prompt_token_count: int = 0
    cached_content_token_count: int = 0
    candidates_token_count: int = 0
    thoughts_token_count: int = 0
    candidates_tokens_details: tuple[Any, ...] = ()


@dataclass
class AiveneResponse:
    """Drop-in response wrapper matching Gemini response.text + response.usage_metadata."""

    text: str
    model_id: str
    usage_metadata: _AiveneUsageMetadata
    raw_json: dict[str, Any]


def get_aivene_api_key() -> str:
    return os.getenv("AIVENE_API_KEY", "").strip()


def get_aivene_base_url(default_url: Optional[str] = None) -> str:
    env_url = os.getenv("AIVENE_BASE_URL", "").strip()
    base = env_url or (default_url or DEFAULT_AIVENE_BASE_URL).strip() or DEFAULT_AIVENE_BASE_URL
    return base.rstrip("/")


def is_aivene_configured() -> bool:
    """Return True only if a real (non-placeholder) AIVENE_API_KEY is present in environment."""
    key = get_aivene_api_key()
    return bool(key) and key.lower() != AIVENE_PLACEHOLDER_KEY and not key.lower().startswith("your_")


def extract_json_payload(raw_text: str) -> Any:
    """Parse strict, markdown-fenced, or trailing-comma JSON returned by Gemini / OpenAI-compatible models."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty JSON response from AI model")

    # Strip optional <think>...</think> reasoning block if a model emits one
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Strip ```json ... ``` fences
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    def _loads_relaxed(candidate: str) -> Any:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            return json.loads(cleaned)

    try:
        return _loads_relaxed(text)
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost JSON object or array
    obj_start = text.find("{")
    arr_start = text.find("[")
    starts = [i for i in (obj_start, arr_start) if i >= 0]
    if not starts:
        raise ValueError(f"AI response did not contain JSON: {text[:160]}")
    first = min(starts)
    open_ch = text[first]
    close_ch = "}" if open_ch == "{" else "]"
    last = text.rfind(close_ch)
    if last <= first:
        raise ValueError(f"AI response JSON truncated: {text[:160]}")
    return _loads_relaxed(text[first : last + 1])


def _extract_message_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return ""


def _extract_usage_adapter(payload: dict[str, Any]) -> _AiveneUsageMetadata:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return _AiveneUsageMetadata()
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_details = usage.get("prompt_tokens_details") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    cached_toks = int(
        (prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else 0)
        or usage.get("prompt_cache_hit_tokens")
        or 0
    )
    reasoning_toks = int(
        (comp_details.get("reasoning_tokens") if isinstance(comp_details, dict) else 0)
        or 0
    )
    text_out = max(0, comp_toks - reasoning_toks) if reasoning_toks > 0 else comp_toks
    return _AiveneUsageMetadata(
        prompt_token_count=prompt_toks,
        cached_content_token_count=cached_toks,
        candidates_token_count=text_out,
        thoughts_token_count=reasoning_toks,
    )


def call_aivene_json_sync(
    *,
    model_id: str,
    prompt: str,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    audio_bytes: Optional[bytes] = None,
    audio_format: str = "wav",
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_sec: float = 55.0,
    disable_reasoning: bool = True,
    expect_json_array: bool = False,
    fallback_models: Sequence[str] = (),
) -> tuple[Any, AiveneResponse, str]:
    """Call Aivene OpenAI-compatible /chat/completions synchronously and return (parsed_json, response, used_model)."""
    key = (api_key or get_aivene_api_key()).strip()
    if not key or key.lower() == AIVENE_PLACEHOLDER_KEY:
        raise AiveneAuthOrBillingError("AIVENE_API_KEY is not configured in .env")

    endpoint = f"{get_aivene_base_url(base_url)}/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    if audio_bytes is not None:
        b64_aud = base64.b64encode(audio_bytes).decode("ascii")
        user_content: Any = [
            {
                "type": "input_audio",
                "input_audio": {"data": b64_aud, "format": (audio_format or "wav").strip().lower()},
            },
            {"type": "text", "text": prompt},
        ]
    elif image_bytes is not None:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        user_content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{image_mime};base64,{b64}"},
            },
        ]
    else:
        user_content = prompt

    models_to_try: list[str] = []
    for m in (model_id, *fallback_models):
        m_clean = (m or "").strip()
        if m_clean and m_clean not in models_to_try:
            models_to_try.append(m_clean)

    timeout = httpx.Timeout(connect=15.0, read=float(timeout_sec), write=30.0, pool=15.0)
    last_exc: Optional[Exception] = None

    with httpx.Client(timeout=timeout) as client:
        for candidate_model in models_to_try:
            # First try with json_object (unless array output like box_2d list) & reasoning_effort="none"
            variants: list[tuple[bool, bool]] = []
            want_json_obj = not expect_json_array
            want_no_reason = bool(disable_reasoning) and any(
                tok in candidate_model.lower()
                for tok in ("qwen3", "nemotron", "gemini-3", "gemini-2.5", "gemma-4", "gemma4", "gpt-5", "glm")
            )
            variants.append((want_json_obj, want_no_reason))
            if want_no_reason:
                variants.append((want_json_obj, False))
            if want_json_obj:
                variants.append((False, False))

            for attempt_idx in range(2):
                for use_json_fmt, use_no_reason in variants:
                    body: dict[str, Any] = {
                        "model": candidate_model,
                        "messages": [{"role": "user", "content": user_content}],
                        "temperature": float(temperature),
                        "max_tokens": int(max_output_tokens),
                    }
                    if use_json_fmt:
                        body["response_format"] = {"type": "json_object"}
                    if use_no_reason:
                        body["reasoning_effort"] = "none"

                    try:
                        resp = client.post(endpoint, headers=headers, json=body)
                    except (httpx.TimeoutException, httpx.TransportError) as net_exc:
                        last_exc = AiveneTransientError(
                            f"Aivene network/timeout error on {candidate_model}: {net_exc}"
                        )
                        if attempt_idx == 0:
                            time.sleep(1.5)
                            break
                        continue

                    status = resp.status_code
                    if status in (401, 402, 403):
                        snippet = resp.text[:240].strip()
                        raise AiveneAuthOrBillingError(
                            f"Aivene authentication or balance error (HTTP {status}): {snippet}"
                        )
                    if status == 400:
                        # Retry without optional response_format / reasoning_effort fields before failing over
                        last_exc = AiveneTransientError(
                            f"Aivene HTTP 400 on {candidate_model}: {resp.text[:220]}"
                        )
                        continue
                    if status == 404:
                        # Model slug unavailable on this provider -> jump straight to next fallback model
                        last_exc = AiveneTransientError(
                            f"Aivene model not found ({candidate_model}): {resp.text[:180]}"
                        )
                        break
                    if status in (408, 429, 500, 502, 503, 504):
                        last_exc = AiveneTransientError(
                            f"Aivene HTTP {status} on {candidate_model}: {resp.text[:200]}"
                        )
                        if attempt_idx == 0:
                            time.sleep(2.0)
                        break

                    if status >= 400:
                        last_exc = AiveneTransientError(
                            f"Aivene HTTP {status} on {candidate_model}: {resp.text[:200]}"
                        )
                        break

                    try:
                        raw_json = resp.json()
                    except Exception as parse_exc:
                        last_exc = AiveneTransientError(f"Invalid JSON body from Aivene: {parse_exc}")
                        break

                    raw_text = _extract_message_text(raw_json)
                    try:
                        parsed = extract_json_payload(raw_text)
                    except Exception as json_exc:
                        last_exc = ValueError(f"Aivene {candidate_model} malformed JSON output: {json_exc}")
                        if attempt_idx == 0:
                            time.sleep(1.0)
                        break

                    wrapped = AiveneResponse(
                        text=raw_text,
                        model_id=candidate_model,
                        usage_metadata=_extract_usage_adapter(raw_json),
                        raw_json=raw_json,
                    )
                    return parsed, wrapped, candidate_model
                else:
                    # All 400 variants failed for this candidate_model -> move to next model
                    break

    raise last_exc or AiveneTransientError(f"Aivene fallback failed for models: {models_to_try}")
