"""Smart Routing 3-Pool QuotaGuard (vision, script, tts) with shared model state & Global Auto-Stop."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar
from zoneinfo import ZoneInfo

from app import CONFIG_PATH
from app.aivene_client import DEFAULT_AIVENE_BASE_URL, is_aivene_configured
from app.db import DatabaseManager
from app.themes import THEME_BIRDS, VALID_THEMES, normalize_selected_theme

T = TypeVar("T")

try:
    _GEMINI_QUOTA_TZ = ZoneInfo("America/Los_Angeles")
except Exception:  # pragma: no cover - fallback only if tzdata unavailable
    _GEMINI_QUOTA_TZ = timezone(timedelta(hours=-8))


def gemini_quota_day_str(now: Optional[datetime] = None) -> str:
    """Return YYYY-MM-DD in Pacific Time (America/Los_Angeles), matching Google Gemini Free Tier RPD reset."""
    dt = now if now is not None else datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_GEMINI_QUOTA_TZ).strftime("%Y-%m-%d")

STATUS_ACTIVE = "ACTIVE"
STATUS_COOLDOWN = "COOLDOWN"
STATUS_EXHAUSTED = "EXHAUSTED"

FALLBACK_AUTO_LOCAL = "auto_local"
FALLBACK_LOCAL_ONLY = "local_only"
FALLBACK_STRICT_GEMINI = "strict_gemini"
VALID_TTS_MODES = (FALLBACK_LOCAL_ONLY, FALLBACK_AUTO_LOCAL, FALLBACK_STRICT_GEMINI)

DAILY_QUOTA_PATTERNS = (
    "per day",
    "per_day",
    "perday",
    "daily quota",
    "daily limit",
    "requestsperday",
    "generaterequestsperday",
    "rpd",
)

MINUTE_QUOTA_PATTERNS = (
    "per minute",
    "per_minute",
    "perminute",
    "requestsperminute",
    "rpm",
)


class GlobalAutoStopError(RuntimeError):
    """Raised when a mandatory Gemini pool is 100% EXHAUSTED and batch must auto-stop."""


class TTSLocalFallbackRequired(RuntimeError):
    """Raised when Gemini TTS pool is exhausted while fallback_mode == 'auto_local'."""


class AiveneFallbackRequired(RuntimeError):
    """Raised when Gemini Free Tier Vision/Script pool is exhausted and Aivene fallback is configured."""


@dataclass
class PoolModelConfig:
    model_id: str
    rpm_limit: int
    min_interval_sec: float


@dataclass
class SharedModelState:
    model_id: str
    status: str = STATUS_ACTIVE
    cooldown_until: float = 0.0
    was_in_cooldown: bool = False
    last_call_ts: float = 0.0
    calls_today: int = 0
    consecutive_503s: int = 0
    last_error: str = ""
    exhausted_reason: str = ""


class QuotaGuard:
    """3-Pool Smart Router enforcing RPM pacing, 3-state tracking, and TTS-aware Global Auto-Stop."""

    def __init__(
        self,
        db: DatabaseManager,
        config_path: Path = CONFIG_PATH,
        on_state_change: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.db = db
        self.config_path = Path(config_path)
        self._on_state_change = on_state_change
        self._lock = threading.RLock()
        self._tracking_date: str = gemini_quota_day_str()

        self.settings: dict[str, Any] = {}
        self.pools: dict[str, list[PoolModelConfig]] = {}
        self.model_states: dict[str, SharedModelState] = {}
        self.local_tts_fallback_active: bool = False
        self.aivene_fallback_pools: dict[str, bool] = {"vision": False, "script": False}
        self.aivene_calls_today: dict[str, int] = {}
        self.auto_stop_reason: Optional[str] = None

        self.reload_settings()

    def set_state_listener(
        self, listener: Optional[Callable[[dict[str, Any]], None]]
    ) -> None:
        self._on_state_change = listener

    def reload_settings(self) -> None:
        """Load pools, pacing, cooldown, and TTS fallback configuration from config/settings.json."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing settings file: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        with self._lock:
            self.settings = data
            raw_pools = data.get("model_pools", {})
            parsed_pools: dict[str, list[PoolModelConfig]] = {}

            for pool_name in ("vision", "script", "tts"):
                entries: list[PoolModelConfig] = []
                for item in raw_pools.get(pool_name, []):
                    model_id = str(item["id"]).strip()
                    rpm_limit = int(item.get("rpm_limit", 5))
                    min_interval = float(item.get("min_interval_sec", 60.0 / max(rpm_limit, 1)))
                    entries.append(
                        PoolModelConfig(
                            model_id=model_id,
                            rpm_limit=rpm_limit,
                            min_interval_sec=min_interval,
                        )
                    )
                    if model_id not in self.model_states:
                        self.model_states[model_id] = SharedModelState(model_id=model_id)
                parsed_pools[pool_name] = entries

            self.pools = parsed_pools

            # Normalize tts_config fallback_mode (honor .env override unless user toggled via dashboard)
            tts_cfg = self.settings.setdefault("tts_config", {})
            env_mode = os.getenv("TTS_FALLBACK_MODE", "").strip().lower()
            if (
                not tts_cfg.get("user_locked")
                and env_mode in VALID_TTS_MODES
            ):
                tts_cfg["fallback_mode"] = env_mode
            elif tts_cfg.get("fallback_mode") not in VALID_TTS_MODES:
                tts_cfg["fallback_mode"] = FALLBACK_LOCAL_ONLY
            if tts_cfg.get("fallback_mode") == FALLBACK_LOCAL_ONLY:
                self.local_tts_fallback_active = True

    @property
    def cooldown_seconds(self) -> float:
        return float(self.settings.get("cooldown_seconds", 65))

    @property
    def active_theme(self) -> str:
        return normalize_selected_theme(self.settings.get("active_theme", THEME_BIRDS))

    def set_active_theme(self, theme_id: str) -> str:
        """Switch active documentary theme ('birds', 'marine', ..., 'all') and persist to settings.json."""
        normalized = str(theme_id or "").strip().lower()
        if normalized not in VALID_THEMES:
            raise ValueError(f"Unsupported theme: {theme_id}. Must be one of {VALID_THEMES}")
        with self._lock:
            self.settings["active_theme"] = normalized
            self._persist_settings_locked()
        self.db.add_log("INFO", "SYSTEM", f"Active documentary theme switched to '{normalized}'.")
        self._notify()
        return normalized

    @property
    def tts_fallback_mode(self) -> str:
        mode = str(
            self.settings.get("tts_config", {}).get("fallback_mode", FALLBACK_LOCAL_ONLY)
        ).strip().lower()
        return mode if mode in VALID_TTS_MODES else FALLBACK_LOCAL_ONLY

    @property
    def tts_config(self) -> dict[str, Any]:
        return dict(self.settings.get("tts_config", {}))

    @property
    def aivene_config(self) -> dict[str, Any]:
        raw = self.settings.get("aivene_config")
        cfg = dict(raw) if isinstance(raw, dict) else {}
        cfg.setdefault("enabled", True)
        cfg.setdefault("base_url", DEFAULT_AIVENE_BASE_URL)
        cfg.setdefault("vision_bulk_model", "qwen3.7-flash")
        cfg.setdefault("vision_precision_model", "gemma-4-31b-it")
        cfg.setdefault("script_model", "qwen3.7-flash")
        cfg.setdefault("species_model", "qwen3.7-flash")
        return cfg

    def is_aivene_fallback_available(self) -> bool:
        """True when Aivene fallback is enabled in settings and AIVENE_API_KEY is configured in .env."""
        return bool(self.aivene_config.get("enabled", True)) and is_aivene_configured()

    def record_aivene_call(self, pool_name: str, model_id: str) -> None:
        with self._lock:
            self._check_day_rollover_locked()
            if self._is_pool_exhausted_locked(pool_name):
                self.aivene_fallback_pools[pool_name] = True
            key = f"aivene/{model_id}"
            self.aivene_calls_today[key] = self.aivene_calls_today.get(key, 0) + 1
        self._notify()

    def set_tts_fallback_mode(self, mode: str) -> str:
        """Toggle between 'local_only', 'auto_local', and 'strict_gemini' and persist to config/settings.json."""
        normalized = mode.strip().lower()
        if normalized not in VALID_TTS_MODES:
            raise ValueError(f"Unsupported TTS fallback mode: {mode}")

        with self._lock:
            tts_cfg = self.settings.setdefault("tts_config", {})
            tts_cfg["fallback_mode"] = normalized
            tts_cfg["user_locked"] = True
            if normalized == FALLBACK_STRICT_GEMINI:
                self.local_tts_fallback_active = False
            elif normalized == FALLBACK_LOCAL_ONLY:
                self.local_tts_fallback_active = True
            self._persist_settings_locked()
            self._refresh_auto_stop_locked()

        self.db.add_log("INFO", "QUOTA", f"TTS fallback mode switched to '{normalized}'.")
        self._notify()
        return normalized

    def _persist_settings_locked(self) -> None:
        tmp_path = self.config_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self.settings, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, self.config_path)

    def reset_daily_quotas(self, reason: str = "Manual reset") -> None:
        """Reset all model states back to ACTIVE and clear daily call counters."""
        with self._lock:
            self._tracking_date = gemini_quota_day_str()
            for state in self.model_states.values():
                state.status = STATUS_ACTIVE
                state.cooldown_until = 0.0
                state.was_in_cooldown = False
                state.calls_today = 0
                state.consecutive_503s = 0
                state.last_error = ""
                state.exhausted_reason = ""
            self.local_tts_fallback_active = self.tts_fallback_mode == FALLBACK_LOCAL_ONLY
            self.aivene_fallback_pools = {"vision": False, "script": False}
            self.aivene_calls_today = {}
            self.auto_stop_reason = None
        self.db.add_log("INFO", "QUOTA", f"Quota states reset ({reason}).")
        self._notify()

    def _check_day_rollover_locked(self) -> None:
        today = gemini_quota_day_str()
        if today != self._tracking_date:
            self._tracking_date = today
            for state in self.model_states.values():
                state.status = STATUS_ACTIVE
                state.cooldown_until = 0.0
                state.was_in_cooldown = False
                state.calls_today = 0
                state.consecutive_503s = 0
                state.last_error = ""
                state.exhausted_reason = ""
            self.local_tts_fallback_active = self.tts_fallback_mode == FALLBACK_LOCAL_ONLY
            self.aivene_fallback_pools = {"vision": False, "script": False}
            self.aivene_calls_today = {}
            self.auto_stop_reason = None
            self.db.add_log(
                "INFO",
                "QUOTA",
                f"New Gemini quota day ({today} PT / 00:00 America/Los_Angeles): all daily RPD pools reset to ACTIVE.",
            )

    def _refresh_cooldowns_locked(self, now: Optional[float] = None) -> None:
        now_ts = time.monotonic() if now is None else now
        for state in self.model_states.values():
            if state.status == STATUS_COOLDOWN and now_ts >= state.cooldown_until:
                state.status = STATUS_ACTIVE
                state.cooldown_until = 0.0
                # Preserve was_in_cooldown=True so immediate 429 on retry escalates to EXHAUSTED

    def _is_pool_exhausted_locked(self, pool_name: str) -> bool:
        entries = self.pools.get(pool_name, [])
        if not entries:
            return True
        return all(
            self.model_states[e.model_id].status == STATUS_EXHAUSTED for e in entries
        )

    def _refresh_auto_stop_locked(self) -> Optional[str]:
        aivene_ok = self.is_aivene_fallback_available()
        vision_exhausted = self._is_pool_exhausted_locked("vision")
        script_exhausted = self._is_pool_exhausted_locked("script")

        if vision_exhausted and aivene_ok:
            self.aivene_fallback_pools["vision"] = True
        if script_exhausted and aivene_ok:
            self.aivene_fallback_pools["script"] = True

        if vision_exhausted and not aivene_ok:
            self.auto_stop_reason = "AUTO-STOPPED: VISION POOL QUOTA EXHAUSTED"
        elif script_exhausted and not aivene_ok:
            self.auto_stop_reason = "AUTO-STOPPED: SCRIPT POOL QUOTA EXHAUSTED"
        elif (
            self.tts_fallback_mode == FALLBACK_STRICT_GEMINI
            and self._is_pool_exhausted_locked("tts")
        ):
            self.auto_stop_reason = "AUTO-STOPPED: GEMINI TTS QUOTA EXHAUSTED"
        else:
            self.auto_stop_reason = None

        if self.tts_fallback_mode == FALLBACK_LOCAL_ONLY:
            self.local_tts_fallback_active = True
        elif (
            self.tts_fallback_mode == FALLBACK_AUTO_LOCAL
            and self._is_pool_exhausted_locked("tts")
        ):
            self.local_tts_fallback_active = True

        return self.auto_stop_reason

    def check_global_auto_stop(self) -> Optional[str]:
        """Return Global Auto-Stop reason if a mandatory pool is 100% EXHAUSTED."""
        with self._lock:
            self._check_day_rollover_locked()
            self._refresh_cooldowns_locked()
            return self._refresh_auto_stop_locked()

    def is_tts_pool_exhausted(self) -> bool:
        with self._lock:
            self._check_day_rollover_locked()
            self._refresh_cooldowns_locked()
            return self._is_pool_exhausted_locked("tts")

    def mark_local_tts_fallback_active(self, active: bool = True) -> None:
        with self._lock:
            self.local_tts_fallback_active = active
        self._notify()

    def _select_candidate_locked(
        self,
        pool_name: str,
        exclude_models: Optional[set[str]] = None,
    ) -> tuple[Optional[PoolModelConfig], float]:
        """Return (active_model_config, shortest_cooldown_wait_sec), skipping any per-call excluded models."""
        now_ts = time.monotonic()
        self._check_day_rollover_locked()
        self._refresh_cooldowns_locked(now_ts)

        excluded = exclude_models or set()
        entries = [e for e in self.pools.get(pool_name, []) if e.model_id not in excluded]
        for entry in entries:
            state = self.model_states[entry.model_id]
            if state.status == STATUS_ACTIVE:
                return entry, 0.0

        cooldown_waits = [
            max(0.5, self.model_states[e.model_id].cooldown_until - now_ts)
            for e in entries
            if self.model_states[e.model_id].status == STATUS_COOLDOWN
        ]
        if cooldown_waits:
            return None, min(cooldown_waits)
        return None, -1.0

    def _classify_exception(self, exc: Exception) -> dict[str, Any]:
        """Classify Gemini API error into status code, daily exhaustion, cooldown, or fatal."""
        code = getattr(exc, "code", None)
        if code is None:
            code = getattr(exc, "status_code", None)
        msg = str(exc)
        msg_lower = msg.lower()

        if code is None:
            m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", msg)
            if m:
                code = int(m.group(1))

        is_auth = code in (401, 403) or "api_key_invalid" in msg_lower or "invalid api key" in msg_lower
        is_not_found = code == 404 or "not_found" in msg_lower or "is not found for api version" in msg_lower
        is_schema_unsupported = (
            code == 400
            and (
                "unknown name \"speechconfig\"" in msg_lower
                or "does not support" in msg_lower
                or "not supported for" in msg_lower
            )
        )
        is_429 = code == 429 or "resource_exhausted" in msg_lower or "too many requests" in msg_lower
        is_timeout = (
            isinstance(exc, (TimeoutError, asyncio.TimeoutError))
            or code in (408, 504)
            or "timed out" in msg_lower
            or "readtimeout" in msg_lower
            or "connecttimeout" in msg_lower
            or "timeout" in msg_lower
        )
        is_503 = (
            is_timeout
            or code in (500, 502, 503, 504)
            or "unavailable" in msg_lower
            or "overloaded" in msg_lower
            or "server disconnected" in msg_lower
            or "remoteprotocolerror" in msg_lower
            or "connection closed" in msg_lower
            or "readerror" in msg_lower
        )
        mentions_minute = any(pat in msg_lower for pat in MINUTE_QUOTA_PATTERNS)
        mentions_daily = any(pat in msg_lower for pat in DAILY_QUOTA_PATTERNS)
        is_daily = is_429 and mentions_daily and not mentions_minute

        return {
            "code": code,
            "message": msg[:300],
            "is_auth": is_auth,
            "is_not_found": is_not_found,
            "is_schema_unsupported": is_schema_unsupported,
            "is_429": is_429,
            "is_503": is_503,
            "is_daily": is_daily,
        }

    def record_success(self, model_id: str) -> None:
        with self._lock:
            state = self.model_states[model_id]
            state.status = STATUS_ACTIVE
            state.was_in_cooldown = False
            state.consecutive_503s = 0
            state.cooldown_until = 0.0
            state.calls_today += 1
            state.last_error = ""
            if any(e.model_id == model_id for e in self.pools.get("tts", [])):
                self.local_tts_fallback_active = False
        self._notify()

    def record_failure(self, pool_name: str, model_id: str, exc: Exception) -> str:
        """Apply 3-status state transition rules and return resulting status."""
        info = self._classify_exception(exc)
        with self._lock:
            self._refresh_cooldowns_locked()
            state = self.model_states[model_id]
            state.last_error = info["message"]

            if info["is_not_found"] or info["is_schema_unsupported"]:
                state.status = STATUS_EXHAUSTED
                code_lbl = info["code"] or "404/400"
                state.exhausted_reason = f"Model unavailable/unsupported ({code_lbl}): {info['message'][:110]}"
                self.db.add_log(
                    "WARNING",
                    "QUOTA",
                    f"[{pool_name.upper()}] {model_id} returned {code_lbl}/unsupported -> skipping to next model in pool.",
                )
            elif info["is_daily"]:
                state.status = STATUS_EXHAUSTED
                state.cooldown_until = 0.0
                state.exhausted_reason = "Daily quota (RPD) reached"
                self.db.add_log(
                    "ERROR",
                    "QUOTA",
                    f"[{pool_name.upper()}] {model_id} hit DAILY quota -> EXHAUSTED.",
                )
            elif info["is_429"]:
                if state.status == STATUS_COOLDOWN:
                    # Another concurrent in-flight request already put this model into COOLDOWN
                    pass
                elif state.was_in_cooldown:
                    state.status = STATUS_EXHAUSTED
                    state.cooldown_until = 0.0
                    state.exhausted_reason = "Repeated 429 immediately after cooldown"
                    self.db.add_log(
                        "ERROR",
                        "QUOTA",
                        f"[{pool_name.upper()}] {model_id} received 429 immediately after cooldown -> EXHAUSTED.",
                    )
                else:
                    state.status = STATUS_COOLDOWN
                    state.was_in_cooldown = True
                    state.cooldown_until = time.monotonic() + self.cooldown_seconds
                    self.db.add_log(
                        "WARNING",
                        "QUOTA",
                        f"[{pool_name.upper()}] {model_id} hit 429 RPM limit -> COOLDOWN {int(self.cooldown_seconds)}s.",
                    )
            elif info["is_503"]:
                if state.status != STATUS_COOLDOWN:
                    state.status = STATUS_COOLDOWN
                    state.consecutive_503s += 1
                    # 1st 503 uses short 20s cooldown; repeated consecutive 503s escalate to 90s so hung models stop stalling jobs
                    overload_wait = (
                        min(self.cooldown_seconds, 20.0)
                        if state.consecutive_503s <= 1
                        else 90.0
                    )
                    state.cooldown_until = time.monotonic() + overload_wait
                    self.db.add_log(
                        "WARNING",
                        "QUOTA",
                        f"[{pool_name.upper()}] {model_id} returned 503/overload (#{state.consecutive_503s}) -> COOLDOWN {int(overload_wait)}s.",
                    )

            self._refresh_auto_stop_locked()
            resulting_status = state.status

        self._notify()
        return resulting_status

    async def execute_with_routing(
        self,
        pool_name: str,
        call_fn: Callable[[str], T],
        *,
        cancel_event: Optional[asyncio.Event] = None,
        on_cooldown_wait: Optional[Callable[[float, str], None]] = None,
        call_timeout_sec: Optional[float] = None,
    ) -> tuple[T, str]:
        """Execute a Gemini call using Smart Routing, proactive RPM pacing, and cooldown failover."""
        if pool_name not in self.pools:
            raise ValueError(f"Unknown model pool: {pool_name}")

        non_quota_retries: dict[str, int] = {}
        failed_models_this_call: set[str] = set()
        last_transient_exc: Optional[Exception] = None
        cooldown_waits_this_call = 0
        max_transient_failover_models = 3  # Primary (2 tries) + at most 2 backup Gemini models (1 try each) -> caps worst-case token multiplier at 4x instead of 12x!

        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled while routing Gemini request")

            if len(failed_models_this_call) >= max_transient_failover_models and last_transient_exc is not None:
                entry, wait_sec = None, -1.0
            else:
                with self._lock:
                    entry, wait_sec = self._select_candidate_locked(
                        pool_name,
                        exclude_models=failed_models_this_call,
                    )

            if entry is None:
                if wait_sec < 0:
                    # If models failed transiently (e.g. malformed/truncated JSON) on this call rather than
                    # hitting true daily RPD limits, fall back for THIS call without marking Gemini exhausted all day.
                    if failed_models_this_call and last_transient_exc is not None:
                        if pool_name == "tts" and self.tts_fallback_mode == FALLBACK_AUTO_LOCAL:
                            self.mark_local_tts_fallback_active(True)
                            raise TTSLocalFallbackRequired(
                                f"Gemini TTS models failed transiently on this call ({type(last_transient_exc).__name__}); using local TTS."
                            ) from last_transient_exc
                        if pool_name in ("vision", "script") and self.is_aivene_fallback_available():
                            self.db.add_log(
                                "WARNING",
                                "QUOTA",
                                f"[{pool_name.upper()}] All active Gemini models failed transiently on this call "
                                f"({type(last_transient_exc).__name__}) -> routing single call to Aivene fallback.",
                            )
                            raise AiveneFallbackRequired(
                                f"Gemini {pool_name} models failed transiently on this call; routing to Aivene fallback."
                            ) from last_transient_exc
                        raise last_transient_exc

                    # 100% of models in this Gemini pool are EXHAUSTED
                    if pool_name == "tts" and self.tts_fallback_mode == FALLBACK_AUTO_LOCAL:
                        self.mark_local_tts_fallback_active(True)
                        self.db.add_log(
                            "WARNING",
                            "QUOTA",
                            "Gemini TTS pool EXHAUSTED -> LOCAL TTS FALLBACK ACTIVE (Kokoro-82M / Edge-TTS).",
                        )
                        raise TTSLocalFallbackRequired(
                            "Gemini TTS pool exhausted; auto_local fallback enabled."
                        )
                    if pool_name in ("vision", "script") and self.is_aivene_fallback_available():
                        with self._lock:
                            already_logged = self.aivene_fallback_pools.get(pool_name, False)
                            self.aivene_fallback_pools[pool_name] = True
                        if not already_logged:
                            self.db.add_log(
                                "WARNING",
                                "QUOTA",
                                f"Gemini Free Tier {pool_name.upper()} pool EXHAUSTED -> "
                                f"AIVENE HYBRID FALLBACK ACTIVE ({self.aivene_config.get('vision_bulk_model')} / {self.aivene_config.get('vision_precision_model')}).",
                            )
                        self._notify()
                        raise AiveneFallbackRequired(
                            f"Gemini Free Tier {pool_name} pool exhausted; routing task to Aivene fallback."
                        )
                    reason = (
                        f"AUTO-STOPPED: GEMINI TTS QUOTA EXHAUSTED"
                        if pool_name == "tts"
                        else f"AUTO-STOPPED: {pool_name.upper()} POOL QUOTA EXHAUSTED"
                    )
                    with self._lock:
                        self.auto_stop_reason = reason
                    self.db.add_log("ERROR", "QUOTA", reason)
                    self._notify()
                    raise GlobalAutoStopError(reason)

                # If Aivene fallback is configured and ALL remaining Gemini models are stuck in a prolonged
                # cooldown (> 25s, e.g. escalated 90s 503 overload or 65s 429 RPM wait) OR we already waited
                # through a cooldown on this exact call and hit 503/429 again, route THIS SINGLE CALL to Aivene
                # immediately instead of stalling the pipeline for 90-110s!
                # (Gemini Free Tier stays untouched so subsequent calls automatically use Gemini once cooled down.)
                if (
                    pool_name in ("vision", "script")
                    and self.is_aivene_fallback_available()
                    and (wait_sec > 25.0 or cooldown_waits_this_call >= 1)
                ):
                    self.db.add_log(
                        "WARNING",
                        "QUOTA",
                        f"[{pool_name.upper()}] Remaining Gemini models in COOLDOWN ({int(wait_sec)}s, "
                        f"waits={cooldown_waits_this_call}) -> routing single call to Aivene fallback instead of stalling.",
                    )
                    raise AiveneFallbackRequired(
                        f"Gemini {pool_name} pool in prolonged/repeated cooldown ({int(wait_sec)}s); routing single call to Aivene."
                    ) from last_transient_exc

                # All non-exhausted models in pool are currently in short COOLDOWN (<= 25s); wait cleanly once
                cooldown_waits_this_call += 1
                self.db.add_log(
                    "WARNING",
                    "QUOTA",
                    f"[{pool_name.upper()}] All available models in COOLDOWN; waiting {int(wait_sec) + 1}s...",
                )
                remaining = wait_sec
                while remaining > 0:
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("Cancelled during cooldown wait")
                    if on_cooldown_wait is not None:
                        on_cooldown_wait(remaining, pool_name)
                    self._notify()
                    step = min(1.0, remaining)
                    await asyncio.sleep(step)
                    remaining -= step
                if on_cooldown_wait is not None:
                    on_cooldown_wait(0.0, pool_name)
                continue

            # Atomically reserve next RPM pacing slot under lock so concurrent callers never collide
            pacing_wait = 0.0
            with self._lock:
                now_ts = time.monotonic()
                state = self.model_states[entry.model_id]
                if state.last_call_ts > 0:
                    earliest_slot = state.last_call_ts + entry.min_interval_sec
                    if earliest_slot > now_ts:
                        pacing_wait = earliest_slot - now_ts
                        state.last_call_ts = earliest_slot
                    else:
                        state.last_call_ts = now_ts
                else:
                    state.last_call_ts = now_ts

            if pacing_wait > 0:
                await self._interruptible_sleep(pacing_wait, cancel_event)

            effective_timeout_sec = (
                float(call_timeout_sec)
                if call_timeout_sec is not None
                else (105.0 if pool_name == "tts" else (65.0 if pool_name == "script" else 50.0))
            )
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(call_fn, entry.model_id),
                    timeout=effective_timeout_sec,
                )
                self.record_success(entry.model_id)
                return result, entry.model_id
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                info = self._classify_exception(exc)
                if info["is_auth"]:
                    self.db.add_log(
                        "ERROR",
                        "QUOTA",
                        f"Gemini API authentication failed ({info['code']}): verify GEMINI_API_KEY in .env.",
                    )
                    raise RuntimeError(
                        f"Gemini API key invalid or unauthorized: {info['message']}"
                    ) from exc

                if (
                    info["is_429"]
                    or info["is_503"]
                    or info["is_not_found"]
                    or info["is_schema_unsupported"]
                ):
                    self.record_failure(pool_name, entry.model_id, exc)
                    continue

                # Transient non-quota error (e.g., network hiccup / malformed or truncated JSON retry)
                # Primary model gets 2 attempts; backup models after a failover get 1 attempt to prevent token multiplication!
                max_attempts_this_model = 2 if not failed_models_this_call else 1
                retries = non_quota_retries.get(entry.model_id, 0) + 1
                non_quota_retries[entry.model_id] = retries
                self.db.add_log(
                    "WARNING",
                    "QUOTA",
                    f"[{pool_name.upper()}] {entry.model_id} transient error (attempt {retries}/{max_attempts_this_model}): {info['message'][:160]}",
                )
                if retries < max_attempts_this_model:
                    await self._interruptible_sleep(2.0, cancel_event)
                    continue

                # Exhausted retries on this specific model -> put on brief 15s cooldown & fail over to
                # the next healthy model in the pool (or single-call Aivene fallback) instead of crashing!
                failed_models_this_call.add(entry.model_id)
                last_transient_exc = exc
                with self._lock:
                    st = self.model_states.get(entry.model_id)
                    if st is not None and st.status == STATUS_ACTIVE:
                        st.status = STATUS_COOLDOWN
                        st.cooldown_until = time.monotonic() + 15.0
                        st.last_error = f"{type(exc).__name__}: {info['message'][:240]}"
                self.db.add_log(
                    "WARNING",
                    "QUOTA",
                    f"[{pool_name.upper()}] {entry.model_id} failed {retries}x ({type(exc).__name__}) -> "
                    f"failing over to next active model in pool.",
                )
                self._notify()
                continue

    async def _interruptible_sleep(
        self, seconds: float, cancel_event: Optional[asyncio.Event]
    ) -> None:
        remaining = seconds
        while remaining > 0:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Interrupted during RPM pacing sleep")
            step = min(0.5, remaining)
            await asyncio.sleep(step)
            remaining -= step

    def get_snapshot(self) -> dict[str, Any]:
        """Return live 3-pool Quota Matrix payload for REST & WebSocket consumers."""
        with self._lock:
            now_ts = time.monotonic()
            self._check_day_rollover_locked()
            self._refresh_cooldowns_locked(now_ts)
            self._refresh_auto_stop_locked()

            pools_payload: dict[str, list[dict[str, Any]]] = {}
            for pool_name, entries in self.pools.items():
                items: list[dict[str, Any]] = []
                for entry in entries:
                    st = self.model_states[entry.model_id]
                    cd_left = (
                        max(0, int(round(st.cooldown_until - now_ts)))
                        if st.status == STATUS_COOLDOWN
                        else 0
                    )
                    items.append(
                        {
                            "id": entry.model_id,
                            "status": st.status,
                            "cooldown_remaining_sec": cd_left,
                            "calls_today": st.calls_today,
                            "rpm_limit": entry.rpm_limit,
                            "min_interval_sec": entry.min_interval_sec,
                            "exhausted_reason": st.exhausted_reason,
                            "last_error": st.last_error,
                        }
                    )
                pools_payload[pool_name] = items

            return {
                "date": self._tracking_date,
                "quota_timezone": "America/Los_Angeles",
                "pools": pools_payload,
                "tts_fallback_mode": self.tts_fallback_mode,
                "local_tts_fallback_active": self.local_tts_fallback_active,
                "local_tts_priority": self.tts_config.get("local_priority", ["kokoro", "edge_tts"]),
                "kokoro_voice": self.tts_config.get("kokoro_voice", "af_sky"),
                "aivene_fallback": {
                    "configured": self.is_aivene_fallback_available(),
                    "active_pools": dict(self.aivene_fallback_pools),
                    "vision_bulk_model": self.aivene_config.get("vision_bulk_model", "qwen3.7-flash"),
                    "vision_precision_model": self.aivene_config.get("vision_precision_model", "gemma-4-31b-it"),
                    "script_model": self.aivene_config.get("script_model", "qwen3.7-flash"),
                    "calls_today": dict(self.aivene_calls_today),
                },
                "auto_stop_reason": self.auto_stop_reason,
                "cooldown_seconds": self.cooldown_seconds,
            }

    def _notify(self) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(self.get_snapshot())
            except Exception:
                pass
