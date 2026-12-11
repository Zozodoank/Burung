"""AvianAutoStudio — Shared paths, Windows-safe cleanup, and subprocess lifecycle utilities."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"
CONFIG_PATH: Path = CONFIG_DIR / "settings.json"
DATA_DIR: Path = PROJECT_ROOT / "data"
DB_PATH: Path = DATA_DIR / "studio.db"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
MODELS_DIR: Path = ASSETS_DIR / "models"
AMBIENCE_DIR: Path = ASSETS_DIR / "ambience"
MUSIC_DIR: Path = ASSETS_DIR / "music"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
TEMP_DIR: Path = PROJECT_ROOT / "temp"
STATIC_DIR: Path = PROJECT_ROOT / "app" / "static"

# Windows subprocess flag to suppress flashing console windows
CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ensure_project_dirs() -> None:
    """Create all required project directories if they do not yet exist."""
    for directory in (
        CONFIG_DIR,
        DATA_DIR,
        ASSETS_DIR,
        MODELS_DIR,
        AMBIENCE_DIR,
        MUSIC_DIR,
        OUTPUT_DIR,
        TEMP_DIR,
        STATIC_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    """Return current UTC timestamp in microsecond ISO-8601 format for strict ordering."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def local_today_str() -> str:
    """Return local date string YYYY-MM-DD."""
    return datetime.now().strftime("%Y-%m-%d")


def local_compact_date() -> str:
    """Return local date string YYYYMMDD for output folder names."""
    return datetime.now().strftime("%Y%m%d")


def slugify(text: str) -> str:
    """Convert species name into a clean Windows-safe filesystem slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "avian_species"


def _clear_readonly_bits(target: Path) -> None:
    """Remove read-only attributes on Windows files/folders before deletion."""
    try:
        if target.is_file() or target.is_symlink():
            os.chmod(target, stat.S_IWRITE)
            return
        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            for name in files:
                try:
                    os.chmod(root_path / name, stat.S_IWRITE)
                except OSError:
                    pass
            for name in dirs:
                try:
                    os.chmod(root_path / name, stat.S_IWRITE)
                except OSError:
                    pass
        os.chmod(target, stat.S_IWRITE)
    except OSError:
        pass


def safe_cleanup(path: Path, retries: int = 5, delay_sec: float = 0.5) -> bool:
    """Windows file-lock safe deletion with retries against PermissionError."""
    target = Path(path)
    if not target.exists():
        return True

    for attempt in range(1, retries + 1):
        try:
            _clear_readonly_bits(target)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            return True
        except (PermissionError, OSError):
            if attempt < retries:
                time.sleep(delay_sec)
    return not target.exists()


class ProcessRegistry:
    """Tracks active child subprocesses so FORCE STOP terminates them cleanly on Windows."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: dict[int, Any] = {}

    def register(self, proc: Any) -> None:
        pid = getattr(proc, "pid", None)
        if pid is None:
            return
        with self._lock:
            self._processes[int(pid)] = proc

    def unregister(self, proc: Any) -> None:
        pid = getattr(proc, "pid", None)
        if pid is None:
            return
        with self._lock:
            self._processes.pop(int(pid), None)

    def active_pids(self) -> list[int]:
        with self._lock:
            return list(self._processes.keys())

    def terminate_all(self) -> int:
        """Force-terminate every tracked subprocess and its Windows process tree."""
        with self._lock:
            snapshot = list(self._processes.items())
            self._processes.clear()

        terminated = 0
        for pid, proc in snapshot:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        shell=False,
                        creationflags=CREATE_NO_WINDOW,
                        check=False,
                        timeout=5,
                    )
                try:
                    proc.kill()
                except Exception:
                    pass
                terminated += 1
            except Exception:
                pass
        return terminated


process_registry = ProcessRegistry()


async def run_tracked_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    cancel_event: asyncio.Event | None = None,
) -> tuple[int, str, str]:
    """Run a subprocess asynchronously with shell=False, PID tracking, and cancel support."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Operation cancelled before subprocess launch")

    kwargs: dict[str, Any] = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if os.name == "nt":
        kwargs["creationflags"] = CREATE_NO_WINDOW

    proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
    process_registry.register(proc)

    comm_task = asyncio.create_task(proc.communicate())
    cancel_task = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )

    try:
        tasks = [comm_task] + ([cancel_task] if cancel_task is not None else [])
        done, pending = await asyncio.wait(
            tasks,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if cancel_task is not None and cancel_task in done:
            _kill_single_process(proc)
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
            raise asyncio.CancelledError("Subprocess force-stopped")

        if comm_task not in done:
            _kill_single_process(proc)
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
            raise TimeoutError(f"Subprocess timed out after {timeout}s: {cmd[0]}")

        stdout_bytes, stderr_bytes = comm_task.result()
        return (
            int(proc.returncode or 0),
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
        )
    except asyncio.CancelledError:
        _kill_single_process(proc)
        if not comm_task.done():
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
        raise
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except asyncio.CancelledError:
                pass
        process_registry.unregister(proc)


def _kill_single_process(proc: Any) -> None:
    """Kill a single subprocess (including tree on Windows)."""
    pid = getattr(proc, "pid", None)
    if pid is not None and os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
                check=False,
                timeout=5,
            )
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
