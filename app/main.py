"""FastAPI server, WebSocket /ws/live hub, static preview serving, and studio REST controls."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import (
    CONFIG_PATH,
    DB_PATH,
    OUTPUT_DIR,
    PROJECT_ROOT,
    STATIC_DIR,
    TEMP_DIR,
    ensure_project_dirs,
    get_augmented_env,
    get_ubuntu_system_info,
    is_headless_linux,
    resolve_binary,
    safe_cleanup,
)
from app.db import DatabaseManager
from app.fonts import select_subtitle_font
from app.quota_guard import FALLBACK_AUTO_LOCAL, FALLBACK_LOCAL_ONLY, FALLBACK_STRICT_GEMINI, VALID_TTS_MODES, QuotaGuard
from app.script_tts_engine import ScriptTTSEngine
from app.species_manager import SpeciesManager
from app.subtitle_engine import SubtitleEngine
from app.themes import VALID_THEMES, list_theme_metadata
from app.video_renderer import VideoRenderer, format_caption_text
from app.vision_judge import VisionJudge
from app.worker import StudioWorker
from app.youtube_scout import YouTubeScout

# Load local .env variables if present
load_dotenv(PROJECT_ROOT / ".env", override=False)


_VIRTUAL_IFACE_PREFIXES = (
    "lo",
    "docker",
    "br-",
    "veth",
    "virbr",
    "lxdbr",
    "incusbr",
    "cni",
    "flannel",
    "podman",
    "cali",
)


def get_studio_port() -> int:
    raw = os.getenv("STUDIO_PORT", "8765").strip()
    try:
        port = int(raw)
        if 1 <= port <= 65535:
            return port
    except ValueError:
        pass
    return 8765


def get_lan_urls(port: Optional[int] = None) -> list[str]:
    """Discover local Wi-Fi / Ethernet / Hotspot LAN IPv4 addresses on Ubuntu for Android access."""
    resolved_port = get_studio_port() if port is None else int(port)
    ips: list[str] = []

    def _add_ip(addr: str) -> None:
        cleaned = (addr or "").strip()
        if (
            cleaned
            and not cleaned.startswith(("127.", "169.254.", "0."))
            and cleaned not in ips
        ):
            ips.append(cleaned)

    # 1. Kernel default outbound route check (no network packets sent)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            _add_ip(sock.getsockname()[0])
        finally:
            sock.close()
    except OSError:
        pass

    # 2. Ubuntu/Linux iproute2 inspection (works even on offline Wi-Fi/Hotspot LANs)
    ip_bin = resolve_binary("ip")
    if os.name != "nt" and ip_bin:
        try:
            proc = subprocess.run(
                [ip_bin, "-4", "-o", "addr", "show", "scope", "global"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
                check=False,
                env=get_augmented_env(),
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    # Format: "2: wlp2s0    inet 192.168.1.42/24 brd ... scope global ..."
                    m = re.match(r"^\d+:\s+([^\s:]+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)/", line.strip())
                    if not m:
                        continue
                    iface, addr = m.group(1), m.group(2)
                    if iface.startswith(_VIRTUAL_IFACE_PREFIXES):
                        continue
                    _add_ip(addr)
        except Exception:
            pass

    # 3. Hostname resolution fallback
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add_ip(str(info[4][0]))
    except OSError:
        pass

    return [f"http://{ip}:{resolved_port}" for ip in ips]


class TTSModeRequest(BaseModel):
    mode: str = Field(..., description="'auto_local' or 'strict_gemini'")


class ThemeSelectRequest(BaseModel):
    theme: str = Field(..., description="Active documentary theme id (e.g. 'birds', 'marine', 'mammals', 'insects', 'reptiles', 'flora_fungi', 'earth_wonders', 'all')")


class ExpandSpeciesRequest(BaseModel):
    count: int = Field(default=200, ge=10, le=500)
    theme: Optional[str] = Field(default=None, description="Optional theme to expand; defaults to active_theme")


class LiveConnectionManager:
    """Thread-safe WebSocket broadcaster for real-time Neon Control Center updates."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, event_type: str, data: Any) -> None:
        if not self._clients:
            return
        payload = {"type": event_type, "data": data}
        dead: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(payload)
            except Exception:
                dead.append(client)
        for ws in dead:
            self._clients.discard(ws)

    def broadcast_threadsafe(self, event_type: str, data: Any) -> None:
        if self._loop is None or self._loop.is_closed() or not self._clients:
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(event_type, data), self._loop)
        except Exception:
            pass


class StudioContainer:
    """Holds initialized service singletons for the FastAPI app lifecycle."""

    def __init__(self) -> None:
        self.ws_manager = LiveConnectionManager()
        self.db = DatabaseManager(DB_PATH)
        self.quota_guard: Optional[QuotaGuard] = None
        self.species_manager: Optional[SpeciesManager] = None
        self.youtube_scout: Optional[YouTubeScout] = None
        self.vision_judge: Optional[VisionJudge] = None
        self.script_tts_engine: Optional[ScriptTTSEngine] = None
        self.subtitle_engine: Optional[SubtitleEngine] = None
        self.video_renderer: Optional[VideoRenderer] = None
        self.worker: Optional[StudioWorker] = None
        self._ticker_task: Optional[asyncio.Task[None]] = None
        self._system_info_cache: Optional[dict[str, Any]] = None

    def _tariff_per_job_idr(self) -> int:
        if self.quota_guard is not None:
            return int(self.quota_guard.settings.get("commercial_tariff_idr_per_job", 1500))
        return 1500

    def sanitize_kpis_for_client(self, raw_kpis: dict[str, Any]) -> dict[str, Any]:
        """Strip internal API production costs and expose commercial per-job tariff (Rp 1.500/job)."""
        tariff = self._tariff_per_job_idr()
        cleaned = {
            k: v
            for k, v in raw_kpis.items()
            if not k.startswith("api_cost_") and not k.startswith("avg_cost_")
        }
        cleaned["tariff_per_job_idr"] = tariff
        cleaned["billing_today_idr"] = int(cleaned.get("completed_today") or 0) * tariff
        cleaned["billing_total_idr"] = int(cleaned.get("total_completed") or 0) * tariff
        return cleaned

    def sanitize_output_for_client(self, row: dict[str, Any]) -> dict[str, Any]:
        """Strip internal API production costs/tokens from finished output items for commercial UI."""
        tariff = self._tariff_per_job_idr()
        hidden = {
            "api_cost_usd",
            "api_cost_idr",
            "api_cost_breakdown",
            "api_cost_breakdown_json",
            "api_tokens_in",
            "api_tokens_out",
        }
        cleaned = {k: v for k, v in row.items() if k not in hidden}
        cleaned["job_tariff_idr"] = tariff
        return cleaned

    @staticmethod
    def sanitize_worker_for_client(worker_snap: dict[str, Any]) -> dict[str, Any]:
        """Strip internal active_job_cost breakdown from worker snapshots sent to clients."""
        return {k: v for k, v in worker_snap.items() if k != "active_job_cost"}

    @staticmethod
    def sanitize_log_for_client(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Hide internal production COST logs and strip legacy '$cost' snippets from live console."""
        if str(entry.get("module") or "").upper() == "COST":
            return None
        msg = str(entry.get("message") or "")
        if "| Cost: $" in msg or "$0 API cost" in msg or "($0)" in msg or "$0)" in msg:
            msg = re.sub(r"\s*\|\s*Cost:\s*\$[0-9.,]+", "", msg)
            msg = re.sub(r"\s*\(\$0\)", "", msg)
            msg = re.sub(r",?\s*\$0(?:\s+API\s+cost)?", "", msg)
            cleaned = dict(entry)
            cleaned["message"] = msg
            return cleaned
        return entry

    def _broadcast_sanitized_event(self, event_type: str, data: Any) -> None:
        if event_type == "kpi_update" and isinstance(data, dict):
            data = self.sanitize_kpis_for_client(data)
        elif event_type == "worker_state" and isinstance(data, dict):
            data = self.sanitize_worker_for_client(data)
        elif event_type == "outputs_update" and isinstance(data, dict):
            raw_outs = data.get("outputs") or []
            data = {"outputs": [self.sanitize_output_for_client(o) for o in raw_outs]}
        self.ws_manager.broadcast_threadsafe(event_type, data)

    def startup(self, loop: asyncio.AbstractEventLoop) -> None:
        ensure_project_dirs()
        self.ws_manager.bind_loop(loop)

        self.db.initialize()

        def _on_log(log_entry: dict[str, Any]) -> None:
            pub = self.sanitize_log_for_client(log_entry)
            if pub is not None:
                self.ws_manager.broadcast_threadsafe("log", pub)

        self.db.set_log_hook(_on_log)
        self.db.recover_from_crash(TEMP_DIR)

        self.quota_guard = QuotaGuard(
            db=self.db,
            config_path=CONFIG_PATH,
            on_state_change=lambda snap: self.ws_manager.broadcast_threadsafe(
                "quota_update", snap
            ),
        )
        self.species_manager = SpeciesManager(db=self.db, quota_guard=self.quota_guard)
        self.species_manager.ensure_seeded()

        settings = self.quota_guard.settings
        res = settings.get("target_resolution", [1440, 2560])
        fps = int(settings.get("fps", 30))
        enc_pref = settings.get("encoder_preference")

        self.youtube_scout = YouTubeScout(db=self.db)
        self.vision_judge = VisionJudge(db=self.db, quota_guard=self.quota_guard)
        self.script_tts_engine = ScriptTTSEngine(db=self.db, quota_guard=self.quota_guard)
        sub_font_size = int(settings.get("subtitle_font_size", 64))
        whisper_model = str(settings.get("whisper_model", "base.en")).strip() or "base.en"
        self.subtitle_engine = SubtitleEngine(
            db=self.db,
            font_size=sub_font_size,
            model_name=whisper_model,
        )
        self.video_renderer = VideoRenderer(
            db=self.db,
            target_resolution=(int(res[0]), int(res[1])),
            fps=fps,
            encoder_preference=enc_pref,
        )
        self.worker = StudioWorker(
            db=self.db,
            quota_guard=self.quota_guard,
            species_manager=self.species_manager,
            youtube_scout=self.youtube_scout,
            vision_judge=self.vision_judge,
            script_tts_engine=self.script_tts_engine,
            subtitle_engine=self.subtitle_engine,
            video_renderer=self.video_renderer,
            on_event=self._broadcast_sanitized_event,
        )
        self._system_info_cache = get_ubuntu_system_info()
        self.db.add_log(
            "INFO",
            "SYSTEM",
            f"AvianAutoStudio ready on {self._system_info_cache.get('distro_name', 'Linux')} "
            f"(Python {self._system_info_cache.get('python_version', '?')}) | "
            f"Species queued: {self.db.get_species_count()} | "
            f"Encoder: {self.video_renderer.encoder.codec} [{self.video_renderer.encoder.badge}].",
        )
        self._ticker_task = loop.create_task(self._cooldown_ticker(), name="quota_ticker")

    async def shutdown(self) -> None:
        if self._ticker_task is not None and not self._ticker_task.done():
            self._ticker_task.cancel()
            try:
                await self._ticker_task
            except asyncio.CancelledError:
                pass
        if self.worker is not None and self.worker.is_running():
            await self.worker.force_stop()

    async def _cooldown_ticker(self) -> None:
        """Broadcast live 1-second quota countdown ticks including final COOLDOWN -> ACTIVE transition."""
        prev_had_cooldown = False
        while True:
            await asyncio.sleep(1.0)
            if self.quota_guard is None:
                continue
            snap = self.quota_guard.get_snapshot()
            has_cooldown = any(
                m["status"] == "COOLDOWN"
                for pool in snap["pools"].values()
                for m in pool
            )
            if has_cooldown or prev_had_cooldown:
                await self.ws_manager.broadcast("quota_update", snap)
            prev_had_cooldown = has_cooldown

    def build_system_health(self, *, refresh: bool = False) -> dict[str, Any]:
        if refresh or self._system_info_cache is None:
            self._system_info_cache = get_ubuntu_system_info()
        info = dict(self._system_info_cache)
        info["js_runtime"] = (
            self.youtube_scout._detect_js_runtime() if self.youtube_scout is not None else None
        )
        font_name, _bold = select_subtitle_font()
        info["subtitle_font"] = font_name
        if self.video_renderer is not None:
            info["encoder"] = {
                "codec": self.video_renderer.encoder.codec,
                "badge": self.video_renderer.encoder.badge,
            }
        return info

    def build_themes_payload(self) -> dict[str, Any]:
        active = self.quota_guard.active_theme if self.quota_guard else "birds"
        counts = self.db.get_theme_counts()
        themes = []
        for item in list_theme_metadata():
            c = counts.get(item["id"], {"pending": 0, "completed": 0, "total": 0})
            themes.append({**item, **c})
        return {"active_theme": active, "themes": themes}

    def build_full_snapshot(self) -> dict[str, Any]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        api_key_ready = bool(api_key and api_key != "your_gemini_api_key_here")
        raw_logs = self.db.get_recent_logs(200)
        pub_logs = [
            cleaned
            for entry in raw_logs
            if (cleaned := self.sanitize_log_for_client(entry)) is not None
        ][-120:]
        active_theme = self.quota_guard.active_theme if self.quota_guard else "birds"
        themes_payload = self.build_themes_payload()
        return {
            "api_key_configured": api_key_ready,
            "network_urls": get_lan_urls(),
            "system": self.build_system_health(),
            "active_theme": active_theme,
            "themes": themes_payload["themes"],
            "worker": (
                self.sanitize_worker_for_client(self.worker.get_worker_snapshot())
                if self.worker
                else {}
            ),
            "kpis": self.sanitize_kpis_for_client(self.db.get_kpis(theme=active_theme)),
            "quota": self.quota_guard.get_snapshot() if self.quota_guard else {},
            "outputs": [self.sanitize_output_for_client(o) for o in self.db.get_recent_outputs(20)],
            "logs": pub_logs,
        }


studio = StudioContainer()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    studio.startup(loop)
    try:
        yield
    finally:
        await studio.shutdown()


app = FastAPI(
    title="AvianAutoStudio — 1440p Smart Router Control Center",
    version="2.1.0",
    lifespan=lifespan,
)

# Ensure static & preview directories exist before mounting
ensure_project_dirs()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/temp", StaticFiles(directory=str(TEMP_DIR)), name="temp")
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return studio.build_full_snapshot()


@app.get("/api/system/health")
async def get_system_health() -> dict[str, Any]:
    return studio.build_system_health(refresh=True)


@app.post("/api/batch/start")
async def start_batch() -> dict[str, Any]:
    if studio.worker is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    result = await studio.worker.start_batch()
    await studio.ws_manager.broadcast("snapshot", studio.build_full_snapshot())
    return result


@app.post("/api/batch/stop-after-current")
async def stop_after_current() -> dict[str, Any]:
    if studio.worker is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    result = await studio.worker.stop_after_current()
    await studio.ws_manager.broadcast(
        "worker_state",
        studio.sanitize_worker_for_client(studio.worker.get_worker_snapshot()),
    )
    return result


@app.post("/api/batch/force-stop")
async def force_stop() -> dict[str, Any]:
    if studio.worker is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    result = await studio.worker.force_stop()
    await studio.ws_manager.broadcast("snapshot", studio.build_full_snapshot())
    return result


@app.post("/api/tts/mode")
async def update_tts_mode(req: TTSModeRequest) -> dict[str, Any]:
    if studio.quota_guard is None:
        raise HTTPException(status_code=503, detail="QuotaGuard not initialized")
    mode = req.mode.strip().lower()
    if mode not in VALID_TTS_MODES:
        raise HTTPException(
            status_code=400,
            detail="mode must be 'local_only', 'auto_local', or 'strict_gemini'",
        )
    applied = studio.quota_guard.set_tts_fallback_mode(mode)
    return {
        "ok": True,
        "tts_fallback_mode": applied,
        "quota": studio.quota_guard.get_snapshot(),
    }


@app.get("/api/themes")
async def get_themes() -> dict[str, Any]:
    return studio.build_themes_payload()


@app.post("/api/theme")
async def update_active_theme(req: ThemeSelectRequest) -> dict[str, Any]:
    if studio.quota_guard is None:
        raise HTTPException(status_code=503, detail="QuotaGuard not initialized")
    theme_id = req.theme.strip().lower()
    if theme_id not in VALID_THEMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported theme '{theme_id}'. Valid options: {', '.join(VALID_THEMES)}",
        )
    applied = studio.quota_guard.set_active_theme(theme_id)
    snap = studio.build_full_snapshot()
    await studio.ws_manager.broadcast("snapshot", snap)
    return {
        "ok": True,
        "active_theme": applied,
        "themes": snap["themes"],
        "kpis": snap["kpis"],
    }


@app.post("/api/species/expand")
async def expand_species(
    req: Optional[ExpandSpeciesRequest] = Body(default=None),
) -> dict[str, Any]:
    if studio.species_manager is None:
        raise HTTPException(status_code=503, detail="SpeciesManager not initialized")
    count = req.count if req is not None else 200
    target_theme = req.theme if (req is not None and req.theme) else None
    try:
        result = await studio.species_manager.expand_species_pool(
            batch_size=count,
            theme=target_theme,
        )
        active_t = studio.quota_guard.active_theme if studio.quota_guard else "birds"
        pub_kpis = studio.sanitize_kpis_for_client(studio.db.get_kpis(theme=active_t))
        await studio.ws_manager.broadcast("snapshot", studio.build_full_snapshot())
        return {"ok": True, **result, "kpis": pub_kpis}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/quota/reset")
async def reset_quota() -> dict[str, Any]:
    if studio.quota_guard is None:
        raise HTTPException(status_code=503, detail="QuotaGuard not initialized")
    studio.quota_guard.reset_daily_quotas("Operator dashboard reset")
    if studio.worker is not None:
        studio.worker.clear_auto_stop_state()
    await studio.ws_manager.broadcast("snapshot", studio.build_full_snapshot())
    return {"ok": True, "quota": studio.quota_guard.get_snapshot()}


@app.get("/api/outputs")
async def get_outputs(limit: int = 20) -> dict[str, Any]:
    safe_limit = max(1, min(100, limit))
    return {"outputs": [studio.sanitize_output_for_client(o) for o in studio.db.get_recent_outputs(safe_limit)]}


def _resolve_safe_output_file(target: Path) -> Path:
    resolved = target.resolve()
    output_root = OUTPUT_DIR.resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Path outside output directory") from exc
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {resolved.name}")
    return resolved


@app.get("/api/outputs/{render_id}/caption")
async def get_output_caption(render_id: int) -> dict[str, Any]:
    """Return structured title, caption, and hashtags ready for 1-tap copy on Android/Desktop."""
    row = studio.db.get_render_by_id(render_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Render record not found")

    meta_path = _resolve_safe_output_file(Path(str(row["metadata_path"])))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    title = str(meta.get("title") or row.get("common_name") or "").strip()
    description = str(meta.get("description") or "").strip()
    hashtags = [str(t).strip() for t in (meta.get("hashtags") or []) if str(t).strip()]
    caption_block, full_txt = format_caption_text(
        title=title, description=description, hashtags=hashtags
    )
    return {
        "render_id": render_id,
        "title": title,
        "description": caption_block,
        "hashtags": hashtags,
        "hashtags_line": " ".join(hashtags),
        "full_text": full_txt,
    }


@app.get("/api/outputs/{render_id}/download/{asset_type}")
async def download_output_asset(render_id: int, asset_type: str) -> FileResponse:
    """Serve mp4, cover, thumbnail (titled), or caption.txt with Content-Disposition: attachment for Android."""
    row = studio.db.get_render_by_id(render_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Render record not found")

    mp4_path = Path(str(row["mp4_path"]))
    out_dir = mp4_path.parent
    slug = re.sub(r"_(?:1080|1440|2160)p$", "", mp4_path.stem)

    kind = asset_type.strip().lower()
    if kind == "mp4":
        file_path = _resolve_safe_output_file(mp4_path)
        return FileResponse(
            str(file_path),
            media_type="video/mp4",
            filename=file_path.name,
        )
    if kind == "cover":
        file_path = _resolve_safe_output_file(Path(str(row["cover_path"])))
        return FileResponse(
            str(file_path),
            media_type="image/jpeg",
            filename=f"{slug}_cover_clean.jpg",
        )
    if kind == "thumbnail":
        titled = out_dir / "thumbnail_titled.jpg"
        chosen = titled if titled.exists() else Path(str(row["cover_path"]))
        file_path = _resolve_safe_output_file(chosen)
        return FileResponse(
            str(file_path),
            media_type="image/jpeg",
            filename=f"{slug}_thumbnail.jpg",
        )
    if kind == "caption":
        cap_file = out_dir / "caption.txt"
        if not cap_file.exists():
            # Generate caption.txt on the fly for older renders
            meta_p = _resolve_safe_output_file(Path(str(row["metadata_path"])))
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            _, full_txt = format_caption_text(
                title=str(meta.get("title") or ""),
                description=str(meta.get("description") or ""),
                hashtags=meta.get("hashtags") or [],
            )
            cap_file.write_text(full_txt, encoding="utf-8")
        file_path = _resolve_safe_output_file(cap_file)
        return FileResponse(
            str(file_path),
            media_type="text/plain; charset=utf-8",
            filename=f"{slug}_caption.txt",
        )

    raise HTTPException(
        status_code=400,
        detail="asset_type must be one of: mp4, cover, thumbnail, caption",
    )


def _resolve_safe_output_folder(mp4_path: Path) -> Optional[Path]:
    """Resolve a render's output subfolder strictly inside OUTPUT_DIR (never OUTPUT_DIR itself)."""
    output_root = OUTPUT_DIR.resolve()
    try:
        folder = mp4_path.resolve().parent
        rel = folder.relative_to(output_root)
    except ValueError:
        return None
    # Must be a subdirectory strictly beneath output/, never output/ itself
    if not rel.parts:
        return None
    return folder


@app.delete("/api/outputs/{render_id}")
async def delete_output(render_id: int) -> dict[str, Any]:
    """1-click delete: remove render record from SQLite and delete its output folder from disk."""
    row = studio.db.get_render_by_id(render_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Render record not found")

    folder = _resolve_safe_output_folder(Path(str(row["mp4_path"])))
    other_uses_folder = (
        folder is not None
        and studio.db.has_other_render_in_folder(folder, exclude_render_id=render_id)
    )

    deleted = studio.db.delete_render_record(render_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Render record not found")

    folder_removed = False
    if folder is not None and folder.exists() and folder.is_dir() and not other_uses_folder:
        folder_removed = safe_cleanup(folder)

    label = str(deleted.get("common_name") or f"render #{render_id}")
    folder_note = folder.name if (folder is not None and folder_removed) else "record only"
    studio.db.add_log(
        "INFO",
        "SYSTEM",
        f"Deleted completed job [{label}] (id={render_id}, cleaned: {folder_note}).",
    )

    outputs = [studio.sanitize_output_for_client(o) for o in studio.db.get_recent_outputs(20)]
    active_t = studio.quota_guard.active_theme if studio.quota_guard else "birds"
    kpis = studio.sanitize_kpis_for_client(studio.db.get_kpis(theme=active_t))
    await studio.ws_manager.broadcast("outputs_update", {"outputs": outputs})
    await studio.ws_manager.broadcast("kpi_update", kpis)
    return {
        "ok": True,
        "deleted_id": render_id,
        "label": label,
        "deleted_folder": str(folder) if folder is not None else None,
        "folder_removed": folder_removed,
        "outputs": outputs,
        "kpis": kpis,
    }


@app.delete("/api/outputs")
async def delete_all_outputs() -> dict[str, Any]:
    """Delete all completed render records and clean every output subfolder inside output/."""
    records = studio.db.list_all_render_records()
    deleted_records = 0
    removed_folders = 0
    output_root = OUTPUT_DIR.resolve()

    for rec in records:
        rid = int(rec["id"])
        folder = _resolve_safe_output_folder(Path(str(rec["mp4_path"])))
        if studio.db.delete_render_record(rid) is not None:
            deleted_records += 1
        if folder is not None and folder.exists() and folder.is_dir():
            if safe_cleanup(folder):
                removed_folders += 1

    # Also clean any remaining orphan subfolders inside output/ while preserving .gitkeep
    if output_root.is_dir():
        for child in list(output_root.iterdir()):
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                if safe_cleanup(child):
                    removed_folders += 1

    studio.db.add_log(
        "INFO",
        "SYSTEM",
        f"Cleared all completed outputs ({deleted_records} record(s), {removed_folders} folder(s) removed).",
    )
    outputs = [studio.sanitize_output_for_client(o) for o in studio.db.get_recent_outputs(20)]
    active_t = studio.quota_guard.active_theme if studio.quota_guard else "birds"
    kpis = studio.sanitize_kpis_for_client(studio.db.get_kpis(theme=active_t))
    await studio.ws_manager.broadcast("outputs_update", {"outputs": outputs})
    await studio.ws_manager.broadcast("kpi_update", kpis)
    return {
        "ok": True,
        "deleted_records": deleted_records,
        "removed_folders": removed_folders,
        "outputs": outputs,
        "kpis": kpis,
    }


@app.post("/api/outputs/{render_id}/open-folder")
async def open_output_folder(render_id: int) -> dict[str, Any]:
    row = studio.db.get_render_by_id(render_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Render record not found")

    mp4_path = Path(str(row["mp4_path"])).resolve()
    folder = mp4_path.parent
    output_root = OUTPUT_DIR.resolve()

    # Security check: only allow opening folders inside AvianAutoStudio/output/
    try:
        folder.relative_to(output_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Path outside output directory") from exc

    if not folder.exists():
        raise HTTPException(status_code=404, detail=f"Folder does not exist: {folder}")

    try:
        if os.name == "nt":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        else:
            if is_headless_linux():
                raise HTTPException(
                    status_code=400,
                    detail=f"Host is running headless (no desktop GUI display). Output folder: {folder}",
                )
            xdg_open = resolve_binary("xdg-open")
            if xdg_open:
                opener_cmd = [xdg_open, str(folder)]
            else:
                gio_bin = resolve_binary("gio")
                if not gio_bin:
                    raise HTTPException(
                        status_code=400,
                        detail=f"xdg-open not installed (sudo apt install xdg-utils). Output folder: {folder}",
                    )
                opener_cmd = [gio_bin, "open", str(folder)]
            subprocess.Popen(
                opener_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                shell=False,
                env=get_augmented_env(),
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to open folder: {exc}") from exc

    return {"ok": True, "opened": str(folder)}


@app.get("/api/logs")
async def get_logs(limit: int = 120) -> dict[str, Any]:
    safe_limit = max(1, min(500, limit))
    return {"logs": studio.db.get_recent_logs(safe_limit)}


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await studio.ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "snapshot", "data": studio.build_full_snapshot()})
        while True:
            # Keep connection alive and accept optional ping messages from dashboard
            msg = await ws.receive_text()
            if msg.strip().lower() == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        studio.ws_manager.disconnect(ws)
    except Exception:
        studio.ws_manager.disconnect(ws)
