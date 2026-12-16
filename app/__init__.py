"""AvianAutoStudio — Shared paths, Ubuntu/Linux-safe cleanup, binary resolution, and process-group utilities."""

from __future__ import annotations

import asyncio
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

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

# Kept for backwards compatibility; only applied on Windows (os.name == "nt")
CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Standard Ubuntu/Linux binary search locations (covers systemd minimal PATH, uv, Deno, Node, Snap)
LINUX_EXTRA_BIN_DIRS: tuple[Path, ...] = (
    Path.home() / ".local" / "bin",
    Path.home() / ".deno" / "bin",
    Path.home() / ".bun" / "bin",
    Path.home() / ".volta" / "bin",
    Path("/usr/local/bin"),
    Path("/usr/bin"),
    Path("/bin"),
    Path("/snap/bin"),
)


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
    """Convert species name into a clean filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "avian_species"


def get_augmented_env(base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Return process environment with standard Ubuntu user/system binary dirs included in PATH."""
    env = dict(os.environ if base_env is None else base_env)
    if os.name == "nt":
        return env

    current_path = env.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p]
    seen = set(parts)

    # Include active virtualenv bin first if present
    venv_bin = Path(sys.executable).resolve().parent
    ordered_additions: list[str] = [str(venv_bin)]
    for candidate in LINUX_EXTRA_BIN_DIRS:
        if candidate.is_dir():
            ordered_additions.append(str(candidate))

    for d in ordered_additions:
        if d not in seen:
            parts.append(d)
            seen.add(d)

    env["PATH"] = os.pathsep.join(parts)
    return env


def resolve_binary(
    name: str,
    extra_candidates: Sequence[str | Path] = (),
) -> Optional[str]:
    """Locate an executable binary across PATH, standard Ubuntu dirs, and extra candidate paths."""
    env = get_augmented_env()
    found = shutil.which(name, path=env.get("PATH"))
    if found:
        p = Path(found)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    for raw in extra_candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    if os.name != "nt":
        for d in LINUX_EXTRA_BIN_DIRS:
            p = d / name
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return None


def resolve_binary_or_name(name: str) -> str:
    """Return absolute path to binary if found, otherwise bare command name."""
    return resolve_binary(name) or name


def discover_vaapi_device() -> Optional[str]:
    """Locate a readable & writable Linux DRM render node (e.g. /dev/dri/renderD128) for VA-API."""
    if os.name == "nt":
        return None

    env_dev = os.getenv("VAAPI_DEVICE", "").strip()
    if env_dev:
        p = Path(env_dev)
        if p.exists() and os.access(p, os.R_OK | os.W_OK):
            return str(p)
        return None

    dri_dir = Path("/dev/dri")
    if not dri_dir.is_dir():
        return None

    for node in sorted(dri_dir.glob("renderD*")):
        if os.access(node, os.R_OK | os.W_OK):
            return str(node)
    return None


def is_headless_linux() -> bool:
    """Return True on Linux/POSIX when no graphical X11 or Wayland display session is present."""
    if os.name == "nt":
        return False
    return not (os.getenv("DISPLAY", "").strip() or os.getenv("WAYLAND_DISPLAY", "").strip())


def parse_os_release() -> dict[str, str]:
    """Parse /etc/os-release into a key-value dict on Linux systems."""
    info: dict[str, str] = {}
    os_release = Path("/etc/os-release")
    if not os_release.is_file():
        return info
    try:
        for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            info[key.strip()] = val.strip().strip('"').strip("'")
    except OSError:
        pass
    return info


def _probe_binary_version_line(binary_path: Optional[str]) -> Optional[str]:
    if not binary_path:
        return None
    try:
        proc = subprocess.run(
            [binary_path, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=False,
            env=get_augmented_env(),
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.splitlines()[0].strip()
    except Exception:
        pass
    return None


def get_ubuntu_system_info() -> dict[str, Any]:
    """Collect lightweight host diagnostics for Ubuntu 22.04-26.04 health checks."""
    os_rel = parse_os_release()
    ffmpeg_bin = resolve_binary("ffmpeg")
    ffprobe_bin = resolve_binary("ffprobe")
    vaapi_dev = discover_vaapi_device()
    dri_nodes = (
        sorted(str(p) for p in Path("/dev/dri").glob("renderD*"))
        if os.name != "nt" and Path("/dev/dri").is_dir()
        else []
    )
    return {
        "os": platform.system(),
        "distro_id": os_rel.get("ID", platform.system().lower()),
        "distro_name": os_rel.get("PRETTY_NAME", platform.platform()),
        "version_id": os_rel.get("VERSION_ID", ""),
        "codename": os_rel.get("VERSION_CODENAME", ""),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "ffmpeg_available": bool(ffmpeg_bin),
        "ffmpeg_path": ffmpeg_bin,
        "ffmpeg_version": _probe_binary_version_line(ffmpeg_bin),
        "ffprobe_available": bool(ffprobe_bin),
        "ffprobe_path": ffprobe_bin,
        "vaapi_device": vaapi_dev,
        "dri_render_nodes": dri_nodes,
        "dri_permission_needed": bool(dri_nodes and not vaapi_dev),
        "headless": is_headless_linux(),
    }


def _ensure_owner_deletable(target: Path) -> None:
    """Restore owner rwx/rw permission bits safely on Linux/POSIX without following symlinks."""
    try:
        if target.is_symlink():
            return
        if target.is_file():
            try:
                mode = target.lstat().st_mode
                os.chmod(target, mode | stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
            return
        if target.is_dir():
            try:
                mode = target.lstat().st_mode
                os.chmod(target, mode | stat.S_IRWXU)
            except OSError:
                pass
            for root, dirs, files in os.walk(target, topdown=True, followlinks=False):
                root_path = Path(root)
                for name in dirs:
                    dp = root_path / name
                    if dp.is_symlink():
                        continue
                    try:
                        os.chmod(dp, dp.lstat().st_mode | stat.S_IRWXU)
                    except OSError:
                        pass
                for name in files:
                    fp = root_path / name
                    if fp.is_symlink():
                        continue
                    try:
                        os.chmod(fp, fp.lstat().st_mode | stat.S_IRUSR | stat.S_IWUSR)
                    except OSError:
                        pass
    except OSError:
        pass


def safe_cleanup(path: Path, retries: int = 5, delay_sec: float = 0.35) -> bool:
    """POSIX- and retry-safe deletion of files, symlinks, and directory trees."""
    target = Path(path)
    if not target.exists() and not target.is_symlink():
        return True

    for attempt in range(1, retries + 1):
        try:
            _ensure_owner_deletable(target)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
            return True
        except (PermissionError, OSError):
            if attempt < retries:
                time.sleep(delay_sec)
    return not target.exists() and not target.is_symlink()


class ProcessRegistry:
    """Tracks active child subprocesses so FORCE STOP terminates entire POSIX process groups cleanly."""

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
        """Force-terminate every tracked subprocess and its entire child process group."""
        with self._lock:
            snapshot = list(self._processes.items())
            self._processes.clear()

        terminated = 0
        for _pid, proc in snapshot:
            try:
                _kill_single_process(proc)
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
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a subprocess asynchronously with shell=False, isolated POSIX session/PGID, and cancel support."""
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Operation cancelled before subprocess launch")

    kwargs: dict[str, Any] = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "env": get_augmented_env(env),
    }
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    if os.name == "nt":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    else:
        # Place subprocess in its own process group so FORCE STOP kills child ffmpeg/deno trees cleanly
        kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
    process_registry.register(proc)

    comm_task = asyncio.create_task(proc.communicate())
    cancel_task = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )

    try:
        tasks = [comm_task] + ([cancel_task] if cancel_task is not None else [])
        done, _pending = await asyncio.wait(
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
    """Kill a single subprocess and its entire process group/tree safely."""
    pid = getattr(proc, "pid", None)
    if pid is not None:
        if os.name == "nt":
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
        else:
            try:
                pgid = os.getpgid(int(pid))
                my_pgid = os.getpgrp()
                if pgid > 0 and pgid != my_pgid:
                    os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    try:
        proc.kill()
    except Exception:
        pass
