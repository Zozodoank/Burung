"""Background batch orchestrator with Graceful Stop, Force Stop subprocess kill, and Audio-First flow."""

from __future__ import annotations

import asyncio
import inspect
import socket
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv

from app import PROJECT_ROOT, TEMP_DIR, local_compact_date, process_registry, safe_cleanup, slugify
from app.aivene_client import AiveneAuthOrBillingError
from app.clipper_director import (
    build_behavior_queries,
    count_distinct_behaviors,
    format_coverage_line,
    missing_behaviors,
    summarize_behavior_coverage,
)
from app.cost_tracker import JobCostTracker
from app.db import DatabaseManager
from app.quota_guard import GlobalAutoStopError, QuotaGuard
from app.script_tts_engine import ScriptTTSEngine
from app.species_manager import SpeciesManager
from app.subtitle_engine import AlignedSegment, SubtitleEngine, WordTiming, generate_ass_subtitles
from app.video_renderer import (
    DirtyFootageRejectedError,
    InsufficientUniqueFootageError,
    VideoRenderer,
    estimate_effective_unique_footage_sec,
    summarize_scene_variety,
)
from app.vocalization_engine import (
    extract_and_verify_bird_vocalization,
    find_cta_split_timestamp,
)
from app.youtube_scout import (
    NetworkUnavailableError,
    YouTubeBotBlockedError,
    YouTubeScout,
    is_network_error_text,
)
from app.themes import THEME_BIRDS, get_theme_profile, resolve_theme_id
from data.seed_species import is_excluded_owl

STATE_IDLE = "IDLE"
STATE_RUNNING = "RUNNING"
STATE_STOPPING_AFTER_CURRENT = "STOPPING_AFTER_CURRENT"
STATE_WAITING_COOLDOWN = "WAITING_COOLDOWN"
STATE_AUTO_STOPPED = "AUTO_STOPPED"
STATE_FORCE_STOPPED = "FORCE_STOPPED"
STATE_ERROR = "ERROR"


def evaluate_end_of_round_footage_gate(
    *,
    downloaded_total: float,
    effective_supply: float,
    diverse_supply: float,
    distinct_scenes: int,
    distinct_behaviors: int,
    active_behavior_sec: float,
    contributing_video_count: int,
    has_clustered_metadata: bool,
    min_verified_clean_sec: float,
    min_packable_required: float,
    min_distinct_scenes: int,
    min_behaviors: int,
    min_active_behavior_sec: float,
) -> tuple[bool, str, int, float]:
    """Evaluate final accumulated footage after scouting rounds with smart high-richness rescue.

    Returns (accepted, smart_note, effective_min_scenes, min_diverse_required).
    Never bypasses minimum clean/packable duration, never permits monotonous <=2-scene videos,
    and never permits passive 0-active-behavior footage when behavior labels are present.
    """
    effective_min_scenes = (
        min_distinct_scenes if contributing_video_count >= 2 else max(5, min_distinct_scenes)
    )
    min_diverse_required = round(min_packable_required * 0.75, 1)

    if downloaded_total < min_verified_clean_sec or effective_supply < min_packable_required:
        return False, "", effective_min_scenes, min_diverse_required

    if not has_clustered_metadata:
        return True, "", effective_min_scenes, min_diverse_required

    scenes_ok = distinct_scenes >= effective_min_scenes and diverse_supply >= min_diverse_required
    behaviors_ok = (
        distinct_behaviors >= min_behaviors
        and active_behavior_sec >= min_active_behavior_sec
    )
    if scenes_ok and behaviors_ok:
        return True, "", effective_min_scenes, min_diverse_required

    # Smart Rescue Case A: Rich multi-scene footage (>=4-5 scenes & sufficient diverse duration)
    # with active behavior (e.g. King Bird-of-Paradise 62s/6 scenes, Solitary Sandpiper 110s/8 scenes,
    # Great Black-backed Gull 64s/4 scenes/15s active, Piping Plover 54s/4 scenes/40s active).
    min_active_case_a = 10.0 if downloaded_total >= 60.0 else max(15.0, min_active_behavior_sec * 0.85)
    single_vid_four_scenes_ok = (
        contributing_video_count == 1
        and distinct_scenes >= 4
        and diverse_supply >= min_diverse_required
        and downloaded_total >= 54.0
        and active_behavior_sec >= 12.0
    )
    if (
        (scenes_ok or single_vid_four_scenes_ok)
        and distinct_behaviors >= 1
        and active_behavior_sec >= min_active_case_a
    ):
        return (
            True,
            f"rich multi-scene footage ({distinct_scenes} distinct scenes, {diverse_supply:.1f}s diverse) "
            f"with strong active behavior ({active_behavior_sec:.0f}s active across {distinct_behaviors} category)",
            effective_min_scenes,
            min_diverse_required,
        )

    # Smart Rescue Case B: Multi-video active footage (>=56s clean across >=2 videos & >=3 distinct scenes
    # with active wildlife motion — e.g. Bateleur Eagle 140.8s/2 videos/96s active, Yellow-faced Parrot 57s/2 videos).
    min_active_case_b = 10.0 if downloaded_total >= 56.0 else max(18.0, min_active_behavior_sec)
    if (
        downloaded_total >= max(min_verified_clean_sec + 6.0, 56.0)
        and contributing_video_count >= 2
        and distinct_scenes >= max(3, min_distinct_scenes - 1)
        and diverse_supply >= min_diverse_required
        and distinct_behaviors >= 1
        and active_behavior_sec >= min_active_case_b
    ):
        return (
            True,
            f"abundant multi-video active footage ({downloaded_total:.1f}s clean across "
            f"{contributing_video_count} videos & {distinct_scenes} scenes, {active_behavior_sec:.0f}s active)",
            effective_min_scenes,
            min_diverse_required,
        )

    return False, "", effective_min_scenes, min_diverse_required


class StudioWorker:
    """Autonomous background production loop orchestrating the full 1440p documentary pipeline."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        quota_guard: QuotaGuard,
        species_manager: SpeciesManager,
        youtube_scout: YouTubeScout,
        vision_judge: Any,
        script_tts_engine: ScriptTTSEngine,
        subtitle_engine: SubtitleEngine,
        video_renderer: VideoRenderer,
        on_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> None:
        self.db = db
        self.quota_guard = quota_guard
        self.species_manager = species_manager
        self.youtube_scout = youtube_scout
        self.vision_judge = vision_judge
        self.script_tts_engine = script_tts_engine
        self.subtitle_engine = subtitle_engine
        self.video_renderer = video_renderer
        self._on_event = on_event

        self.state: str = STATE_IDLE
        self.stage: str = "IDLE"
        self.banner_message: str = "System standby. Ready to launch autonomous batch."
        self.cooldown_wait_sec: int = 0
        self.cooldown_pool: Optional[str] = None

        self._task: Optional[asyncio.Task[None]] = None
        self._stop_after_current_flag: bool = False
        self._cancel_event: asyncio.Event = asyncio.Event()
        self._current_species: Optional[dict[str, Any]] = None
        self._current_job_dir: Optional[Path] = None
        self._current_cost_tracker: Optional[JobCostTracker] = None

        self.inspector: dict[str, Any] = self._empty_inspector()

    def set_event_callback(
        self, callback: Optional[Callable[[str, dict[str, Any]], None]]
    ) -> None:
        self._on_event = callback

    def _empty_inspector(self) -> dict[str, Any]:
        return {
            "species": None,
            "latest_grid_url": None,
            "evaluating_video_id": None,
            "evaluating_title": None,
            "candidates": [],
            "weighted_clean_percent": 0.0,
            "accumulated_seconds": 0.0,
            "min_clean_percent": self.vision_judge.min_clean_percent,
            "target_clean_duration_sec": self.vision_judge.target_clean_duration_sec,
        }

    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def get_worker_snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "stage": self.stage,
            "banner_message": self.banner_message,
            "stop_after_current": self._stop_after_current_flag,
            "cooldown_wait_sec": self.cooldown_wait_sec,
            "cooldown_pool": self.cooldown_pool,
            "active_species": self._current_species,
            "active_job_cost": (
                self._current_cost_tracker.summary()
                if self._current_cost_tracker is not None
                else None
            ),
            "inspector": self.inspector,
            "encoder": {
                "codec": self.video_renderer.encoder.codec,
                "badge": self.video_renderer.encoder.badge,
            },
        }

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event_type, payload)
            except Exception:
                pass

    def _set_status(
        self,
        *,
        state: Optional[str] = None,
        stage: Optional[str] = None,
        banner: Optional[str] = None,
        cooldown_sec: int = 0,
        cooldown_pool: Optional[str] = None,
    ) -> None:
        if state is not None:
            self.state = state
        if stage is not None:
            self.stage = stage
        if banner is not None:
            self.banner_message = banner
        self.cooldown_wait_sec = max(0, int(round(cooldown_sec)))
        self.cooldown_pool = cooldown_pool
        self._emit("worker_state", self.get_worker_snapshot())

    def _handle_inspector_update(self, inspector_data: dict[str, Any]) -> None:
        self.inspector = inspector_data
        self._emit("inspector_update", inspector_data)

    def _handle_cooldown_wait(self, remaining_sec: float, pool_name: str) -> None:
        if remaining_sec <= 0:
            resumed_state = (
                STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING
            )
            species_label = (
                self._current_species["common_name"] if self._current_species else "active job"
            )
            self._set_status(
                state=resumed_state,
                stage=f"RESUMING ({pool_name.upper()})",
                banner=f"Cooldown complete — resuming {pool_name.upper()} pool for {species_label}...",
                cooldown_sec=0,
                cooldown_pool=None,
            )
            return
        self._set_status(
            state=STATE_WAITING_COOLDOWN,
            stage=f"COOLDOWN ({pool_name.upper()})",
            banner=f"All active models in {pool_name.upper()} pool are cooling down — resuming in {int(remaining_sec) + 1}s...",
            cooldown_sec=int(remaining_sec) + 1,
            cooldown_pool=pool_name,
        )

    def clear_auto_stop_state(self) -> None:
        """Return worker from AUTO_STOPPED back to IDLE after operator resets quota state."""
        if self.state == STATE_AUTO_STOPPED and not self.is_running():
            self._set_status(
                state=STATE_IDLE,
                stage="IDLE",
                banner="Quota state reset by operator. Ready to launch batch.",
            )

    async def start_batch(self) -> dict[str, Any]:
        """Launch autonomous production loop in the background."""
        if self.is_running():
            return {"ok": False, "message": "Batch worker is already running.", "state": self.state}

        # Hot-reload .env so updates to GEMINI_API_KEY or YTDLP_COOKIES_* apply immediately
        load_dotenv(PROJECT_ROOT / ".env", override=True)

        auto_stop = self.quota_guard.check_global_auto_stop()
        if auto_stop:
            self._set_status(
                state=STATE_AUTO_STOPPED,
                stage="QUOTA EXHAUSTED",
                banner=auto_stop,
            )
            return {"ok": False, "message": auto_stop, "state": self.state}

        self._stop_after_current_flag = False
        self._cancel_event = asyncio.Event()
        self._set_status(
            state=STATE_RUNNING,
            stage="STARTING",
            banner="Autonomous batch engine active — picking next species...",
        )
        self.db.add_log("INFO", "SYSTEM", "Batch production started by operator.")
        self._task = asyncio.create_task(self._batch_loop(), name="avian_batch_worker")
        return {"ok": True, "message": "Batch started.", "state": self.state}

    async def stop_after_current(self) -> dict[str, Any]:
        """Gracefully wait until 1 completed video output is delivered, then stop cleanly."""
        if not self.is_running():
            return {"ok": False, "message": "Batch worker is not running.", "state": self.state}

        self._stop_after_current_flag = True
        species_name = (
            self._current_species["common_name"] if self._current_species else "current job"
        )
        self._set_status(
            state=STATE_STOPPING_AFTER_CURRENT,
            banner=(
                f"Stop After Current aktif — menyelesaikan 1 video output "
                f"({species_name}, atau spesies berikutnya bila dilewati) lalu berhenti otomatis."
            ),
        )
        self.db.add_log(
            "WARNING",
            "SYSTEM",
            f"STOP AFTER CURRENT requested: will halt cleanly only after delivering 1 completed video output "
            f"(starting with {species_name}).",
        )
        return {
            "ok": True,
            "message": "Will stop cleanly after 1 completed video output is saved.",
            "state": self.state,
        }

    def _is_species_completed(self, species_id: int) -> bool:
        """Return True iff SQLite confirms this species reached status='completed'."""
        try:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT status FROM species WHERE id = ?", (int(species_id),)
                ).fetchone()
                return bool(row and row["status"] == "completed")
            finally:
                conn.close()
        except Exception:
            return False

    async def force_stop(self) -> dict[str, Any]:
        """Immediately terminate active subprocesses, cancel batch task, and clean workspace."""
        self._stop_after_current_flag = True
        self._cancel_event.set()
        killed = process_registry.terminate_all()

        task = self._task
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=6.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        # Restore any interrupted species back to pending so queue integrity is preserved
        if self._current_species is not None:
            self.db.reset_species_to_pending(
                self._current_species["id"],
                note="Restored to pending after FORCE STOP",
            )
            self._current_species = None

        if self._current_job_dir is not None:
            safe_cleanup(self._current_job_dir)
            self._current_job_dir = None

        self._set_status(
            state=STATE_FORCE_STOPPED,
            stage="IDLE",
            banner=f"FORCE STOPPED by operator ({killed} subprocess(es) terminated, temp cleaned).",
        )
        self.db.add_log(
            "ERROR",
            "SYSTEM",
            f"FORCE STOP executed: killed {killed} active subprocess(es) and cleaned active workspace.",
        )
        self._emit("kpi_update", self.db.get_kpis(theme=self.quota_guard.active_theme))
        return {"ok": True, "killed_processes": killed, "state": self.state}

    async def _wait_for_network_recovery(self, reason: str) -> None:
        """Pause batch cleanly without losing species until internet/DNS resolves www.youtube.com again."""
        self.db.add_log(
            "WARNING",
            "SYSTEM",
            f"Network/DNS outage detected ({reason[:150]}). Pausing batch and waiting for internet recovery...",
        )
        attempt = 0
        while not self._cancel_event.is_set():
            attempt += 1
            wait_sec = 15
            self._set_status(
                state=STATE_WAITING_COOLDOWN,
                stage="WAITING NETWORK",
                banner=f"Internet / DNS terputus — menunggu koneksi pulih (cek ulang #{attempt} dalam {wait_sec}s)...",
                cooldown_sec=wait_sec,
                cooldown_pool="network",
            )
            for rem in range(wait_sec, 0, -1):
                if self._cancel_event.is_set():
                    raise asyncio.CancelledError("Cancelled while waiting for network recovery")
                self.cooldown_wait_sec = rem
                await asyncio.sleep(1.0)
            try:
                await asyncio.to_thread(socket.getaddrinfo, "www.youtube.com", 443)
                resumed_state = (
                    STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING
                )
                self._set_status(
                    state=resumed_state,
                    stage="RESUMING",
                    banner="Koneksi internet pulih — melanjutkan produksi otomatis...",
                    cooldown_sec=0,
                    cooldown_pool=None,
                )
                self.db.add_log("INFO", "SYSTEM", "Internet/DNS connectivity restored — resuming batch.")
                return
            except OSError:
                continue

    async def _batch_loop(self) -> None:
        """Continuous round-robin production loop until stopped, exhausted, or queue depleted."""
        try:
            while not self._cancel_event.is_set():
                auto_stop = self.quota_guard.check_global_auto_stop()
                if auto_stop:
                    self._set_status(
                        state=STATE_AUTO_STOPPED,
                        stage="QUOTA EXHAUSTED",
                        banner=auto_stop,
                    )
                    self.db.add_log("ERROR", "QUOTA", auto_stop)
                    break

                species = self.species_manager.pick_next_species()
                if species is None:
                    # Auto-replenish queue from Earth's ~11,000 authentic wild bird species so batch never stalls at 0 pending!
                    auto_added = 0
                    for exp_try in range(1, 3):
                        if self._cancel_event.is_set():
                            raise asyncio.CancelledError("Cancelled during species auto-expansion")
                        self._set_status(
                            state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
                            stage="EXPANDING SPECIES",
                            banner=f"Antrean spesies habis — menambah otomatis +120 spesies burung liar baru (percobaan {exp_try}/2)...",
                        )
                        self.db.add_log(
                            "INFO",
                            "SPECIES",
                            f"Pending species queue empty — auto-expanding +120 authentic wild bird species (attempt {exp_try}/2)...",
                        )
                        try:
                            exp_res = await self.species_manager.expand_species_pool(
                                batch_size=120,
                                cancel_event=self._cancel_event,
                            )
                            auto_added = int((exp_res or {}).get("added") or 0)
                            self._emit("kpi_update", self.db.get_kpis(theme=self.quota_guard.active_theme))
                            if auto_added > 0:
                                species = self.species_manager.pick_next_species()
                                if species is not None:
                                    break
                        except asyncio.CancelledError:
                            raise
                        except AiveneAuthOrBillingError as aiv_exc:
                            self._set_status(
                                state=STATE_ERROR,
                                stage="AIVENE BILLING/KEY",
                                banner=str(aiv_exc),
                            )
                            self.db.add_log("ERROR", "QUOTA", str(aiv_exc))
                            species = None
                            break
                        except GlobalAutoStopError as stop_exc:
                            self._set_status(
                                state=STATE_AUTO_STOPPED,
                                stage="QUOTA EXHAUSTED",
                                banner=str(stop_exc),
                            )
                            species = None
                            break
                        except Exception as exp_exc:
                            self.db.add_log(
                                "WARNING",
                                "SPECIES",
                                f"Auto-expansion attempt {exp_try}/2 failed: {str(exp_exc)[:180]}",
                            )
                            if exp_try == 1:
                                await asyncio.sleep(2.0)

                    if species is None:
                        if self.state not in (STATE_ERROR, STATE_AUTO_STOPPED):
                            self._set_status(
                                state=STATE_IDLE,
                                stage="QUEUE COMPLETE",
                                banner="Antrean spesies habis & auto-expand belum berhasil. Periksa API key / koneksi atau klik + EXPAND SPECIES.",
                            )
                            self.db.add_log(
                                "WARNING",
                                "SPECIES",
                                "No pending species remaining in queue after auto-expansion attempt.",
                            )
                        break

                self._current_species = species
                self._emit("kpi_update", self.db.get_kpis(theme=self.quota_guard.active_theme))

                produced_output = False
                try:
                    proc_res = await self._process_single_species(species)
                    produced_output = (proc_res is True) or (
                        proc_res is None and self._is_species_completed(species["id"])
                    )
                except YouTubeBotBlockedError as bot_exc:
                    self.db.reset_species_to_pending(
                        species["id"],
                        note=f"Deferred due to YouTube anti-bot gate: {bot_exc}",
                    )
                    self._set_status(
                        state=STATE_ERROR,
                        stage="YOUTUBE ANTI-BOT",
                        banner=str(bot_exc),
                    )
                    self.db.add_log("ERROR", "SCOUT", str(bot_exc))
                    break
                except NetworkUnavailableError as net_exc:
                    self.db.reset_species_to_pending(
                        species["id"],
                        note=f"Deferred during temporary internet/DNS outage: {net_exc}",
                    )
                    await self._wait_for_network_recovery(str(net_exc))
                    continue
                except AiveneAuthOrBillingError as aiv_exc:
                    self.db.reset_species_to_pending(
                        species["id"],
                        note=f"Deferred due to Aivene API key/balance issue: {aiv_exc}",
                    )
                    self._set_status(
                        state=STATE_ERROR,
                        stage="AIVENE BILLING/KEY",
                        banner=str(aiv_exc),
                    )
                    self.db.add_log("ERROR", "QUOTA", str(aiv_exc))
                    break
                except GlobalAutoStopError as stop_exc:
                    self.db.reset_species_to_pending(
                        species["id"],
                        note=f"Deferred due to quota auto-stop: {stop_exc}",
                    )
                    self._set_status(
                        state=STATE_AUTO_STOPPED,
                        stage="QUOTA EXHAUSTED",
                        banner=str(stop_exc),
                    )
                    break
                except asyncio.CancelledError:
                    self.db.reset_species_to_pending(
                        species["id"],
                        note="Interrupted by FORCE STOP",
                    )
                    raise
                except RuntimeError as rt_exc:
                    msg = str(rt_exc)
                    if "GEMINI_API_KEY" in msg or "API key invalid" in msg:
                        self.db.reset_species_to_pending(species["id"], note=msg)
                        self._set_status(
                            state=STATE_ERROR,
                            stage="CONFIG ERROR",
                            banner=msg,
                        )
                        self.db.add_log("ERROR", "SYSTEM", msg)
                        break
                    self.db.mark_species_failed(species["id"], msg)
                    self.db.add_log(
                        "ERROR",
                        "SYSTEM",
                        f"Species failed [{species['common_name']}]: {msg}",
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    if is_network_error_text(msg):
                        self.db.reset_species_to_pending(
                            species["id"],
                            note=f"Deferred during temporary internet/DNS outage: {msg}",
                        )
                        await self._wait_for_network_recovery(msg)
                        continue
                    self.db.mark_species_failed(species["id"], msg)
                    self.db.add_log(
                        "ERROR",
                        "SYSTEM",
                        f"Unexpected failure for [{species['common_name']}]: {msg}",
                    )
                finally:
                    if self._current_job_dir is not None:
                        safe_cleanup(self._current_job_dir)
                        self._current_job_dir = None
                    self._current_cost_tracker = None
                    if self.inspector.get("latest_grid_url"):
                        self.inspector["latest_grid_url"] = None
                        self._emit("inspector_update", self.inspector)
                    self._current_species = None
                    self._emit("kpi_update", self.db.get_kpis(theme=self.quota_guard.active_theme))
                    self._emit("outputs_update", {"outputs": self.db.get_recent_outputs(20)})

                if self._stop_after_current_flag:
                    if produced_output:
                        self._stop_after_current_flag = False
                        self._set_status(
                            state=STATE_IDLE,
                            stage="IDLE",
                            banner=(
                                f"Graceful stop complete — video output [{species['common_name']}] "
                                f"berhasil selesai & tersimpan."
                            ),
                        )
                        self.db.add_log(
                            "INFO",
                            "SYSTEM",
                            f"Batch halted cleanly after delivering completed video output [{species['common_name']}].",
                        )
                        break

                    # Active species was skipped/aborted/failed without saving an MP4 output:
                    # keep STOP AFTER CURRENT armed and continue until 1 finished video output is saved!
                    self._set_status(
                        state=STATE_STOPPING_AFTER_CURRENT,
                        stage="NEXT SPECIES",
                        banner=(
                            f"Stop After Current aktif — [{species['common_name']}] tidak menghasilkan video, "
                            f"lanjut ke spesies berikutnya sampai 1 video output selesai..."
                        ),
                    )
                    self.db.add_log(
                        "WARNING",
                        "SYSTEM",
                        f"STOP AFTER CURRENT tetap aktif: [{species['common_name']}] belum menghasilkan video output "
                        f"-> melanjutkan ke spesies berikutnya sampai 1 video selesai ter-render.",
                    )

                # Brief breather between species
                await asyncio.sleep(1.5)
        except asyncio.CancelledError:
            self.state = STATE_FORCE_STOPPED
            raise
        finally:
            self._task = None

    async def _process_single_species(self, species: dict[str, Any]) -> bool:
        """Execute strict Audio-First pipeline for a single bird/fowl species. Return True iff an MP4 was delivered."""
        name = species["common_name"]
        slug = slugify(name)
        job_id = f"{local_compact_date()}_{slug}_{uuid.uuid4().hex[:6]}"
        job_dir = TEMP_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        self._current_job_dir = job_dir
        cost_tracker = JobCostTracker(
            pricing_config=self.quota_guard.settings.get("api_pricing")
        )
        self._current_cost_tracker = cost_tracker

        # Reset inspector for this species
        self._handle_inspector_update(
            {
                "species": species,
                "latest_grid_url": None,
                "evaluating_video_id": None,
                "evaluating_title": None,
                "candidates": [],
                "weighted_clean_percent": 0.0,
                "accumulated_seconds": 0.0,
                "min_clean_percent": self.vision_judge.min_clean_percent,
                "target_clean_duration_sec": self.vision_judge.target_clean_duration_sec,
            }
        )

        # 1 & 2. Iterative Multi-Video Scout -> Partial HD Download -> Zero-Leak Scrub Loop
        # Guard: never process excluded owls/burung hantu when running the wild birds theme
        sp_theme = resolve_theme_id(species)
        theme_prof = get_theme_profile(sp_theme)
        if sp_theme == THEME_BIRDS and is_excluded_owl(
            str(species.get("common_name") or ""),
            str(species.get("scientific_name") or ""),
            str(species.get("category") or ""),
        ):
            self.db.mark_species_skipped(
                species["id"],
                "Excluded: owl / burung hantu (minim adegan & rawan konten AI)",
            )
            self.db.add_log("WARNING", "SPECIES", f"Blocked owl species [{name}] before scouting.")
            return False

        # Never discard clean clips if video #1 falls short: keep verified-clean clips
        # and top up with additional videos of the SAME species (up to 3 rounds) until quota/duration is satisfied.
        min_verified_clean_sec = float(getattr(self.vision_judge, "min_verified_clean_sec", 60.0))
        min_output_sec = float(getattr(self.vision_judge, "min_output_duration_sec", 50.0))
        max_output_sec = float(getattr(self.vision_judge, "max_output_duration_sec", 84.0))
        reserve_ratio = float(getattr(self.vision_judge, "unique_footage_reserve_ratio", 0.78))
        min_clip_sec = float(getattr(self.vision_judge, "min_continuous_clip_sec", 3.5))
        min_packable_required = min(
            max(44.0, min_verified_clean_sec - 3.0),
            min_output_sec + 6.0,
        )
        max_download_sec = float(getattr(self.vision_judge, "max_download_footage_sec", 180.0))
        max_download_height = int(
            self.quota_guard.settings.get("max_download_height", self.video_renderer.width)
        )
        max_footage_rounds = max(1, int(self.quota_guard.settings.get("max_footage_rounds", 4)))
        min_action_clip_dur = max(
            35.0, float(self.quota_guard.settings.get("min_action_clip_duration_sec", 45.0))
        )

        downloaded_clips: list[Any] = []
        contributing_candidates: list[Any] = []
        vision_models_used: list[str] = []
        tried_video_ids: set[str] = set()
        tried_queries: set[str] = set()
        shared_hash_sets: list[Any] = []
        last_stage1_reason = "No eligible clean footage found."

        async def _acquire_and_scrub_round(
            *,
            round_tag: str,
            stage_banner: str,
            target_stage1_sec: Optional[float],
            max_dl_sec: float,
            include_extended: bool,
            max_cands: Optional[int],
            priority_queries: Optional[list[str]] = None,
            min_source_dur_override: Optional[float] = None,
            disable_scene_cap: bool = False,
        ) -> tuple[Any, list[Any], list[Any]]:
            self._set_status(
                state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
                stage="SCOUT & VISION 9:16",
                banner=stage_banner,
            )
            scout_kwargs: dict[str, Any] = dict(
                species=species,
                job_id=job_id,
                job_dir=job_dir,
                vision_judge=self.vision_judge,
                cancel_event=self._cancel_event,
                on_inspector_update=self._handle_inspector_update,
                on_cooldown_wait=self._handle_cooldown_wait,
                cost_tracker=cost_tracker,
                exclude_video_ids=tried_video_ids,
                prior_hash_sets=shared_hash_sets,
                prior_queries=tried_queries,
                priority_queries=priority_queries,
                target_clean_sec_override=target_stage1_sec,
                include_extended_queries=include_extended,
                max_candidates_override=max_cands,
            )
            scout_sig = inspect.signature(self.youtube_scout.scout_and_judge_species).parameters
            has_scout_varkw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in scout_sig.values()
            )
            if min_source_dur_override is not None and (
                "min_source_duration_override" in scout_sig or has_scout_varkw
            ):
                scout_kwargs["min_source_duration_override"] = min_source_dur_override
            if disable_scene_cap and ("disable_scene_cap" in scout_sig or has_scout_varkw):
                scout_kwargs["disable_scene_cap"] = True
            round_acc = await self.youtube_scout.scout_and_judge_species(**scout_kwargs)
            for ev in round_acc.all_evaluated:
                tried_video_ids.add(ev.video_id)
            for m in round_acc.vision_models_used:
                if m and m not in vision_models_used:
                    vision_models_used.append(m)

            if round_acc.passed:
                round_cands = list(round_acc.accepted_candidates)
                round_usable = list(round_acc.usable_clips)
            else:
                # Keep genuinely clean non-AI candidates (including 1-scene 4K videos capped to max_single_scene_sec
                # and short 45s action clips >=12s, OR long 4K docs with >=30% & >=30s clean spans!)
                # Stage 2 zero-tolerance scrub still audits every single downloaded frame at 0% tolerance.
                eff_min_contrib = min(
                    float(self.vision_judge.min_candidate_contribution_sec),
                    max(10.0, float(getattr(self.vision_judge, "max_single_scene_sec", 16.0)) - 2.0),
                )
                round_cands = [
                    c
                    for c in round_acc.all_evaluated
                    if c.usable_clips
                    and not any("ai_generated" in str(r).lower() for r in (c.reject_reasons or []))
                    and (
                        (
                            c.clean_percentage >= self.vision_judge.min_clean_percent
                            and c.usable_seconds >= eff_min_contrib
                        )
                        or (c.clean_percentage >= 30.0 and c.usable_seconds >= 18.0)
                    )
                ]
                round_usable = [clip for c in round_cands for clip in c.usable_clips]

            if not round_usable:
                return round_acc, [], []

            round_dir = job_dir / round_tag
            round_dir.mkdir(parents=True, exist_ok=True)
            self._set_status(
                state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
                stage="PARTIAL HD DOWNLOAD",
                banner=f"Downloading {len(round_usable)} clean HD clip section(s) for {name} ({round_tag})...",
            )
            round_dl = await self.youtube_scout.download_approved_sections(
                round_usable,
                job_dir=round_dir,
                cancel_event=self._cancel_event,
                max_total_sec=max_dl_sec,
                max_height=max_download_height,
                species=species,
            )
            if not round_dl:
                return round_acc, round_cands, []

            if hasattr(self.vision_judge, "scrub_downloaded_clips"):
                self._set_status(
                    state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
                    stage="ZERO-LEAK HD SCRUB",
                    banner=f"Scrubbing downloaded HD clips ({round_tag}) to block humans, text & replays for {name}...",
                )
                round_clean = await self.vision_judge.scrub_downloaded_clips(
                    species=species,
                    downloaded_clips=round_dl,
                    job_dir=round_dir,
                    sample_step_sec=2.0,
                    cancel_event=self._cancel_event,
                    on_cooldown_wait=self._handle_cooldown_wait,
                    cost_tracker=cost_tracker,
                )
            else:
                round_clean = list(round_dl)

            return round_acc, round_cands, round_clean

        downloaded_total = 0.0
        effective_supply = 0.0
        distinct_scenes = 0
        diverse_supply = 0.0
        min_distinct_scenes = int(getattr(self.vision_judge, "min_distinct_scenes", 4))
        target_distinct_scenes = int(getattr(self.vision_judge, "target_distinct_scenes", 6))
        max_single_scene_sec = float(getattr(self.vision_judge, "max_single_scene_sec", 12.0))
        target_behaviors = int(getattr(self.vision_judge, "target_distinct_behaviors", 5))
        min_behaviors = min(
            int(getattr(self.vision_judge, "min_distinct_behaviors", 2)),
            int(theme_prof.min_distinct_behaviors),
        )
        behavior_coverage: dict[str, float] = {}
        distinct_behaviors = 0
        active_behavior_sec = 0.0
        min_active_behavior_sec = round(
            max(10.0 if min_behaviors <= 1 else 18.0, min_output_sec * (0.20 if min_behaviors <= 1 else 0.35)),
            1,
        )

        rounds_completed = 0
        for round_num in range(1, max_footage_rounds + 1):
            rounds_completed = round_num
            is_topup = round_num > 1
            missing_now = missing_behaviors(species, behavior_coverage, limit=4) if is_topup else []
            behavior_priority_queries = (
                build_behavior_queries(species, missing_now, limit=3)
                if is_topup and distinct_behaviors < target_behaviors
                else []
            )
            deficit_sec = max(
                min_verified_clean_sec - downloaded_total,
                min_packable_required - effective_supply,
                min_packable_required - diverse_supply,
                max(0, target_distinct_scenes - distinct_scenes) * 14.0 if is_topup else 0.0,
                max(0, target_behaviors - distinct_behaviors) * 12.0 if is_topup else 0.0,
            )
            target_s1 = (
                None
                if not is_topup
                else round(
                    max(
                        35.0,
                        min(self.vision_judge.target_clean_duration_sec, deficit_sec * 2.2 + 15.0),
                    ),
                    1,
                )
            )
            max_dl_this = (
                max_download_sec
                if not is_topup
                else round(max(60.0, min(max_download_sec, deficit_sec * 2.6 + 25.0)), 1)
            )
            banner_txt = (
                f"[{species['category'].upper()}] Scouting & evaluating 9:16 footage for {name}..."
                if not is_topup
                else f"[{species['category'].upper()}] Topping up {name} with more clean videos (+{deficit_sec:.0f}s / scene variety round {round_num}/{max_footage_rounds})..."
            )

            # Top-up rounds (2..4) relax minimum source duration to 45s so punchy BBC/NatGeo wild action clips
            # (flying, diving, hunting, nesting, chicks, courtship) are unlocked instead of only 3+ min static tripods!
            round_acc, round_cands, round_clean = await _acquire_and_scrub_round(
                round_tag=f"round_{round_num}",
                stage_banner=banner_txt,
                target_stage1_sec=target_s1,
                max_dl_sec=max_dl_this,
                include_extended=is_topup,
                max_cands=3 if is_topup else None,
                priority_queries=behavior_priority_queries,
                min_source_dur_override=min_action_clip_dur if is_topup else None,
            )
            last_stage1_reason = round_acc.summary_reason or last_stage1_reason

            if round_clean:
                downloaded_clips.extend(round_clean)
                clean_vids = {c.video_id for c in round_clean}
                for cand in round_cands:
                    if cand.video_id in clean_vids and all(
                        existing.video_id != cand.video_id for existing in contributing_candidates
                    ):
                        contributing_candidates.append(cand)
                downloaded_total = sum(c.duration for c in downloaded_clips)
                effective_supply = estimate_effective_unique_footage_sec(
                    downloaded_clips, min_clip_sec=min_clip_sec
                )
                distinct_scenes, diverse_supply = summarize_scene_variety(
                    downloaded_clips,
                    min_clip_sec=min_clip_sec,
                    max_single_scene_sec=max_single_scene_sec,
                )
                behavior_coverage = summarize_behavior_coverage(downloaded_clips)
                distinct_behaviors = count_distinct_behaviors(behavior_coverage)
                active_behavior_sec = round(sum(behavior_coverage.values()), 1)
                self.db.add_log(
                    "INFO",
                    "DIRECTOR",
                    f"Behavior coverage [{name}] after round {round_num}: {distinct_behaviors}/{target_behaviors} distinct behaviors "
                    f"({active_behavior_sec:.0f}s active | {format_coverage_line(behavior_coverage)}).",
                )
                if is_topup:
                    self.db.add_log(
                        "INFO",
                        "VISION",
                        f"Top-up round {round_num}/{max_footage_rounds} for [{name}] added +{sum(c.duration for c in round_clean):.1f}s "
                        f"-> accumulated {downloaded_total:.1f}s verified-clean ({effective_supply:.1f}s packable, "
                        f"{distinct_scenes} distinct scene(s) across {len(contributing_candidates)} video(s)).",
                    )

            has_clustered_metadata = any(
                int(getattr(c, "scene_cluster_id", -1)) >= 0 for c in downloaded_clips
            )
            effective_target_scenes = (
                max(5, target_distinct_scenes - 1)
                if len(contributing_candidates) >= 2
                else target_distinct_scenes
            )
            behaviors_ready = (not has_clustered_metadata) or (
                distinct_behaviors >= max(min_behaviors, 3 if not is_topup else min_behaviors)
                and active_behavior_sec >= min_active_behavior_sec
            )
            topup_multi_video_ready = (
                is_topup
                and downloaded_total >= max(min_verified_clean_sec + 15.0, 65.0)
                and effective_supply >= min_packable_required
                and diverse_supply >= min_packable_required
                and len(contributing_candidates) >= 2
                and distinct_scenes >= min_distinct_scenes
                and behaviors_ready
            )
            if (
                downloaded_clips
                and (
                    topup_multi_video_ready
                    or (
                        downloaded_total >= min_verified_clean_sec
                        and effective_supply >= min_packable_required
                        and diverse_supply >= min_packable_required
                        and distinct_scenes >= effective_target_scenes
                        and (
                            (distinct_behaviors >= target_behaviors and active_behavior_sec >= min_active_behavior_sec)
                            or (is_topup and behaviors_ready)
                        )
                    )
                )
            ):
                break

            # Stop early ONLY if extended action queries already found zero remaining eligible YouTube videos
            if round_num >= 3 and not round_acc.all_evaluated:
                break
            # Fast-fail: every search query already used -> more rounds would only repeat identical searches
            if is_topup and getattr(round_acc, "queries_exhausted", False):
                self.db.add_log(
                    "INFO", "SCOUT",
                    f"[{name}] all search queries exhausted -> stopping top-up early instead of repeating searches.",
                )
                break
            # Fast-fail dead-end species: <12s (or <18s monotonous 1-scene) after 2 full rounds,
            # or <32s after 3 rounds -> skip early instead of burning 12-18 minutes on a low-footage species!
            if (
                round_num >= 2
                and (downloaded_total < 12.0 or (downloaded_total < 18.0 and distinct_scenes <= 1))
            ) or (round_num >= 3 and downloaded_total < 32.0):
                self.db.add_log(
                    "INFO", "SCOUT",
                    f"[{name}] fast-fail: only {downloaded_total:.1f}s verified-clean ({distinct_scenes} scene(s)) after round {round_num} "
                    f"-> skipping instead of spending rounds up to {max_footage_rounds}.",
                )
                break

            if round_num < max_footage_rounds:
                next_deficit = max(
                    0.0,
                    min_verified_clean_sec - downloaded_total,
                    min_packable_required - diverse_supply,
                )
                variety_note = (
                    f"only {distinct_scenes}/{effective_target_scenes} distinct scene(s)"
                    if distinct_scenes < effective_target_scenes
                    else (
                        f"only {distinct_behaviors}/{target_behaviors} distinct behaviors ({active_behavior_sec:.0f}s active)"
                        if distinct_behaviors < target_behaviors or active_behavior_sec < min_active_behavior_sec
                        else f"+{next_deficit:.1f}s needed"
                    )
                )
                self.db.add_log(
                    "INFO",
                    "SCOUT",
                    f"Keeping {downloaded_total:.1f}s verified-clean ({distinct_scenes} scene(s) across {len(contributing_candidates)} video(s)) "
                    f"for [{name}] and searching additional {name} action videos ({variety_note}, "
                    f"round {round_num + 1}/{max_footage_rounds})...",
                )

        has_clustered_metadata = any(
            int(getattr(c, "scene_cluster_id", -1)) >= 0 for c in downloaded_clips
        )
        gate_passed, smart_gate_note, effective_min_scenes, min_diverse_required = (
            evaluate_end_of_round_footage_gate(
                downloaded_total=downloaded_total,
                effective_supply=effective_supply,
                diverse_supply=diverse_supply,
                distinct_scenes=distinct_scenes,
                distinct_behaviors=distinct_behaviors,
                active_behavior_sec=active_behavior_sec,
                contributing_video_count=len(contributing_candidates),
                has_clustered_metadata=has_clustered_metadata,
                min_verified_clean_sec=min_verified_clean_sec,
                min_packable_required=min_packable_required,
                min_distinct_scenes=min_distinct_scenes,
                min_behaviors=min_behaviors,
                min_active_behavior_sec=min_active_behavior_sec,
            )
        )
        if not downloaded_clips or not gate_passed:
            reason = (
                last_stage1_reason
                if downloaded_total <= 0.0 and not contributing_candidates
                else (
                    f"Rejected after {max(1, rounds_completed)} scout/top-up round(s): accumulated {downloaded_total:.1f}s "
                    f"verified-clean ({diverse_supply:.1f}s diverse across {distinct_scenes} visual scene(s), "
                    f"{distinct_behaviors} distinct active behavior(s) / {active_behavior_sec:.0f}s active "
                    f"across {len(contributing_candidates)} video(s)); need >= {min_verified_clean_sec:.0f}s clean, "
                    f">= {effective_min_scenes} distinct scenes ({min_diverse_required:.0f}s diverse), and "
                    f">= {min_behaviors} distinct active behaviors ({min_active_behavior_sec:.0f}s active) so video is dynamic & varied."
                )
            )
            self.db.mark_species_skipped(species["id"], reason)
            self.db.add_log("WARNING", "VISION", f"Skipped [{name}]: {reason}")
            return False
        if smart_gate_note:
            self.db.add_log(
                "INFO",
                "DIRECTOR",
                f"Smart quality gate accepted [{name}]: {smart_gate_note}.",
            )

        # Compute weighted cleanliness across all contributing source videos
        if contributing_candidates:
            tot_cand_sec = sum(max(1.0, c.usable_seconds) for c in contributing_candidates)
            weighted_clean_avg = round(
                sum(c.clean_percentage * max(1.0, c.usable_seconds) for c in contributing_candidates)
                / max(1.0, tot_cand_sec),
                2,
            )
        else:
            weighted_clean_avg = 100.0

        # Detect & verify optional pure natural bird vocalization clip (species-gated + bioacoustic + Whisper + AI purity)
        # so the script can naturally invite viewers to hear the wild bird's real voice right before the CTA.
        vocal_showcase = await extract_and_verify_bird_vocalization(
            species=species,
            cleaned_clips=downloaded_clips,
            job_dir=job_dir,
            subtitle_engine=self.subtitle_engine,
            db=self.db,
            target_duration_sec=4.4,
            cancel_event=self._cancel_event,
            quota_guard=self.quota_guard,
            cost_tracker=cost_tracker,
            on_cooldown_wait=self._handle_cooldown_wait,
        )
        vocal_dur_reserve = vocal_showcase.duration if vocal_showcase is not None else 0.0

        # Adapt script duration to stay safely below verified-clean unique footage supply (>= 22% / >= 7.5s reserve pool)
        avail_for_narr = max(38.0, effective_supply - vocal_dur_reserve)
        safe_floor = min(
            max(38.0, min_output_sec - vocal_dur_reserve),
            max(38.0, avail_for_narr - 7.5),
        )
        target_duration_sec = round(
            min(
                max(min_output_sec, max_output_sec - vocal_dur_reserve),
                max(safe_floor, avail_for_narr * reserve_ratio),
            ),
            1,
        )
        reserve_headroom = max(0.0, effective_supply - target_duration_sec - vocal_dur_reserve)
        self.db.add_log(
            "INFO",
            "SCRIPT",
            f"Adaptive duration plan for [{name}]: {downloaded_total:.1f}s verified-clean "
            f"({effective_supply:.1f}s packable across {max(1, len(contributing_candidates))} video(s)) -> "
            f"targeting {target_duration_sec:.1f}s narration"
            + (f" + {vocal_dur_reserve:.1f}s natural bird call" if vocal_dur_reserve > 0 else "")
            + f" (~{reserve_headroom:.1f}s unused reserve for 0% scene repetition).",
        )

        # 3. Audio-First Step A: 6-Segment Documentary Scriptwriter (Script Pool)
        self._set_status(
            state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
            stage="SCRIPTWRITER",
            banner=f"Crafting {target_duration_sec:.0f}s 6-segment BBC-style script for {name}...",
        )
        available_behaviors = [
            beh for beh, sec in sorted(behavior_coverage.items(), key=lambda kv: -kv[1]) if sec >= 3.5
        ]
        # Build concise visual scene brief ($0) so scriptwriter adapts naturally to actual captured visuals
        _beh_en = {
            "singing_calling": "singing/calling",
            "hunting_foraging": "hunting/foraging",
            "flight_soaring": "flying/soaring",
            "nest_building": "nest building",
            "nest_eggs": "incubating eggs",
            "feeding_chicks": "feeding chicks",
            "colony_flocking": "flocking/colony life",
            "courtship_dance": "courtship display",
            "territorial_chase": "chasing rivals",
            "bathing_preening": "bathing/preening",
            "unique_behavior": "unique wild behavior",
        }
        brief_parts = [
            f"{_beh_en[b]} ({behavior_coverage[b]:.0f}s)"
            for b in available_behaviors
            if b in _beh_en
        ]
        idle_sec = max(0.0, downloaded_total - sum(behavior_coverage.values()))
        if idle_sec >= 6.0:
            brief_parts.append(f"wild habitat & close-up views ({idle_sec:.0f}s)")
        visual_scene_brief = (
            f"{distinct_scenes} distinct wild camera scenes across {max(1, len(contributing_candidates))} video(s): "
            + (", ".join(brief_parts) if brief_parts else "natural wild habitat & close-up behavior")
        )
        if distinct_behaviors < min_behaviors:
            self.db.add_log(
                "WARNING",
                "DIRECTOR",
                f"[{name}] only {distinct_behaviors} distinct behavior(s) found (target {target_behaviors}); "
                f"director will maximize variety with scene/angle alternation.",
            )
        script_kwargs: dict[str, Any] = dict(
            target_duration_sec=target_duration_sec,
            has_vocalization_showcase=(vocal_showcase is not None),
            cancel_event=self._cancel_event,
            on_cooldown_wait=self._handle_cooldown_wait,
            cost_tracker=cost_tracker,
        )
        gen_params = inspect.signature(self.script_tts_engine.generate_script).parameters
        has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in gen_params.values())
        if "available_behaviors" in gen_params or has_varkw:
            script_kwargs["available_behaviors"] = available_behaviors
        if "visual_scene_brief" in gen_params or has_varkw:
            script_kwargs["visual_scene_brief"] = visual_scene_brief
        script = await self.script_tts_engine.generate_script(species, **script_kwargs)

        # 4. Audio-First Step B: 1-Call Gemini TTS -> Local Kokoro-82M / Edge-TTS Fallback -> -14 LUFS
        self._set_status(
            state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
            stage="TTS NARRATION",
            banner=f"Generating warm documentary narration (-14 LUFS) for {name}...",
        )
        narration = await self.script_tts_engine.synthesize_master_narration(
            script=script,
            job_dir=job_dir,
            cancel_event=self._cancel_event,
            on_cooldown_wait=self._handle_cooldown_wait,
            cost_tracker=cost_tracker,
        )

        # 5. Audio-First Step C: Local faster-whisper Word Alignment & Clean .ass Subtitles (+ dynamic hook & CTA)
        # Run Whisper BEFORE duration-fitting so any accidental TTS prompt preamble is trimmed first
        # without falsely speeding up a natural-length narration!
        self._set_status(
            state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
            stage="WHISPER ALIGNMENT",
            banner=f"Aligning 6 audio segments & generating clean .ass subtitles for {name}...",
        )
        sub_result = await self.subtitle_engine.transcribe_and_align(
            master_wav_path=narration.master_wav_path,
            total_audio_duration=narration.duration_sec,
            script_segments=script.segments,
            output_ass_path=job_dir / "subtitles.ass",
            video_hook=script.video_hook,
            cta_overlay=script.cta_overlay,
            cancel_event=self._cancel_event,
        )

        effective_audio_dur = (
            sub_result.trimmed_duration_sec
            if sub_result.trimmed_duration_sec > 0
            else narration.duration_sec
        )

        # Prevent post-trim TTS pacing overshoots from exhausting unique footage reserve
        max_safe_narration_sec = round(min(max_output_sec + 2.0, effective_supply * 0.82), 1)
        if (
            hasattr(self.script_tts_engine, "fit_narration_duration")
            and effective_audio_dur > max_safe_narration_sec + 0.35
        ):
            narration.duration_sec = effective_audio_dur
            fitted = await self.script_tts_engine.fit_narration_duration(
                narration,
                max_duration_sec=max_safe_narration_sec,
                cancel_event=self._cancel_event,
            )
            if fitted.duration_sec < effective_audio_dur - 0.05:
                t_scale = fitted.duration_sec / max(0.01, effective_audio_dur)
                narration = fitted
                effective_audio_dur = fitted.duration_sec
                sub_result.words = [
                    WordTiming(
                        word=w.word,
                        start=round(w.start * t_scale, 3),
                        end=round(w.end * t_scale, 3),
                    )
                    for w in sub_result.words
                ]
                scaled_segs: list[AlignedSegment] = []
                for idx_s, seg_a in enumerate(sub_result.aligned_segments):
                    st_s = 0.0 if idx_s == 0 else round(seg_a.seg_start * t_scale, 3)
                    en_s = (
                        round(effective_audio_dur, 3)
                        if idx_s == len(sub_result.aligned_segments) - 1
                        else round(seg_a.seg_end * t_scale, 3)
                    )
                    scaled_segs.append(
                        AlignedSegment(
                            action_tag=seg_a.action_tag,
                            text=seg_a.text,
                            seg_start=st_s,
                            seg_end=max(st_s + 0.5, en_s),
                        )
                    )
                sub_result.aligned_segments = scaled_segs
                sub_result.trimmed_duration_sec = effective_audio_dur
                font_sz = int(getattr(self.subtitle_engine, "font_size", 74))
                await asyncio.to_thread(
                    generate_ass_subtitles,
                    sub_result.words,
                    sub_result.ass_path,
                    fallback_segments=sub_result.aligned_segments,
                    font_size=font_sz,
                    video_hook=script.video_hook,
                    cta_overlay=script.cta_overlay,
                    total_audio_duration=effective_audio_dur,
                )

        # Anchor natural bird vocalization right BEFORE the final spoken Like & Subscribe CTA
        if vocal_showcase is not None:
            vocal_showcase.insert_at_sec = find_cta_split_timestamp(
                sub_result.words,
                sub_result.aligned_segments,
                effective_audio_dur,
            )

        # 6. Audio-First Step D: Vertical GPU/CPU Render synced to Whisper durations + Ducking + Cover
        # If final shot gate exhausts reserve (e.g. hidden text/watermark inside video #1), top up ONCE from another
        # video of the SAME species and retry render reusing the already-paid Script + TTS + Whisper!
        render_out = None
        for render_attempt in range(1, 3):
            self._set_status(
                state=STATE_STOPPING_AFTER_CURRENT if self._stop_after_current_flag else STATE_RUNNING,
                stage=f"RENDERING {self.video_renderer.width}P",
                banner=(
                    f"Rendering {self.video_renderer.width}x{self.video_renderer.height} Short "
                    f"({effective_audio_dur:.1f}s) for {name} via {self.video_renderer.encoder.badge}..."
                ),
            )
            vision_models_str = ", ".join(vision_models_used) or "vision-pool"
            source_ids = list(dict.fromkeys(c.video_id for c in downloaded_clips))
            render_work_dir = job_dir if render_attempt == 1 else (job_dir / f"render_retry_{render_attempt}")
            render_work_dir.mkdir(parents=True, exist_ok=True)
            try:
                render_out = await self.video_renderer.render_final_short(
                    species=species,
                    script=script,
                    aligned_segments=sub_result.aligned_segments,
                    downloaded_clips=downloaded_clips,
                    master_wav_path=narration.master_wav_path,
                    ass_path=sub_result.ass_path,
                    audio_duration_sec=effective_audio_dur,
                    job_dir=render_work_dir,
                    clean_score_avg=weighted_clean_avg,
                    candidates_used=max(1, len(source_ids)),
                    source_video_ids=source_ids,
                    vision_model_used=vision_models_str,
                    tts_engine_used=narration.tts_engine_used,
                    vision_judge=self.vision_judge,
                    cost_tracker=cost_tracker,
                    on_cooldown_wait=self._handle_cooldown_wait,
                    vocalization_showcase=vocal_showcase,
                    cancel_event=self._cancel_event,
                )
                break
            except (DirtyFootageRejectedError, InsufficientUniqueFootageError) as dirty_exc:
                if render_attempt == 1:
                    self.db.add_log(
                        "WARNING",
                        "VISION",
                        f"Render gate exhausted reserve for [{name}] ({dirty_exc}). "
                        f"Scouting 1 additional clean {name} video to rescue render (reusing existing Script + TTS + Whisper)...",
                    )
                    _, rescue_cands, rescue_clean = await _acquire_and_scrub_round(
                        round_tag="round_render_rescue",
                        stage_banner=f"Scouting fresh backup {name} video to rescue render (reusing existing Script/TTS)...",
                        target_stage1_sec=round(max(45.0, min(110.0, effective_audio_dur * 0.9)), 1),
                        max_dl_sec=round(max(90.0, min(max_download_sec, effective_audio_dur * 1.4)), 1),
                        include_extended=True,
                        max_cands=3,
                        min_source_dur_override=min_action_clip_dur,
                        disable_scene_cap=True,
                    )
                    rescue_dur = sum(c.duration for c in rescue_clean)
                    if rescue_clean and rescue_dur >= 6.0:
                        # Prioritize brand-new clean clips ahead of previous footage so clean scenes come first
                        downloaded_clips = list(rescue_clean) + list(downloaded_clips)
                        rescue_vids = {c.video_id for c in rescue_clean}
                        for cand in rescue_cands:
                            if cand.video_id in rescue_vids and all(
                                existing.video_id != cand.video_id for existing in contributing_candidates
                            ):
                                contributing_candidates.append(cand)
                        self.db.add_log(
                            "INFO",
                            "VISION",
                            f"Render rescue acquired +{rescue_dur:.1f}s fresh verified-clean {name} footage -> retrying render...",
                        )
                        continue

                self.db.mark_species_skipped(species["id"], str(dirty_exc))
                self.db.add_log("WARNING", "VISION", f"Aborted render for [{name}]: {dirty_exc}")
                return False

        if render_out is None:
            return False

        # Recompute final cost summary AFTER final Pass 1 shot gate
        api_cost_summary = cost_tracker.summary()
        vision_models_str = ", ".join(vision_models_used) or "vision-pool"
        final_source_ids = list(dict.fromkeys(c.video_id for c in downloaded_clips))

        # 7. Persist completion and render_history (including per-job API cost) to SQLite
        self.db.record_render_history(
            species_id=species["id"],
            mp4_path=render_out.mp4_path,
            metadata_path=render_out.metadata_path,
            cover_path=render_out.cover_path,
            duration_sec=render_out.duration_sec,
            clean_score_avg=weighted_clean_avg,
            candidates_used=max(1, len(final_source_ids)),
            vision_model_used=vision_models_str,
            script_model_used=script.script_model_used,
            tts_engine_used=narration.tts_engine_used,
            encoder_used=render_out.encoder_used,
            api_cost_summary=api_cost_summary,
            theme=sp_theme,
        )
        self.db.mark_species_completed(species["id"], render_out.output_dir)
        tariff_idr = int(self.quota_guard.settings.get("commercial_tariff_idr_per_job", 1500))
        self.db.add_log(
            "INFO",
            "SYSTEM",
            f"DELIVERED [{sp_theme.upper()}] [{name}] -> {render_out.mp4_path.name} "
            f"(Vision: {vision_models_str} | Script: {script.script_model_used} | TTS: {narration.tts_engine_used} | "
            f"Tarif: Rp {tariff_idr:,}).",
        )
        return True
