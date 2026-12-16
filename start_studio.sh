#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AvianAutoStudio — Ubuntu 22.04 - 26.04 Launcher
# ============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:$PATH"

OPEN_BROWSER=1
CLI_HOST=""
CLI_PORT=""

usage() {
  cat <<'EOF'
Usage: ./start_studio.sh [OPTIONS]

Options:
  --no-browser          Do not auto-open browser (auto-enabled on SSH/headless servers)
  --host <address>      Bind host (default: STUDIO_HOST from .env or 0.0.0.0)
  --port <port>         Bind port (default: STUDIO_PORT from .env or 8765)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    --host)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --host requires an IP/hostname argument" >&2
        exit 1
      fi
      CLI_HOST="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --port requires a port number argument" >&2
        exit 1
      fi
      CLI_PORT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

echo "============================================================================"
echo "  AVIAN AUTO STUDIO // UBUNTU 1440P SMART ROUTER"
echo "============================================================================"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "[SETUP] .venv not found. Running ./install_ubuntu.sh --skip-tests first..."
  "$SCRIPT_DIR/install_ubuntu.sh" --skip-tests
fi

# Verify core Python imports are present inside .venv
if ! "$VENV_PY" -c "import fastapi, uvicorn, websockets, google.genai, yt_dlp, PIL, imagehash, faster_whisper, edge_tts, kokoro_onnx, soundfile, numpy, pydantic, aiofiles, dotenv, httpx" >/dev/null 2>&1; then
  echo "[SETUP] Installing missing Python dependencies into .venv ..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -r "$SCRIPT_DIR/requirements.txt"
  else
    "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"
  fi
fi

# Ensure .env exists
if [[ ! -f "$SCRIPT_DIR/.env" && -f "$SCRIPT_DIR/.env.example" ]]; then
  cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
  echo "[WARN]  Created .env from .env.example — set GEMINI_API_KEY before starting a batch."
fi

# Check FFmpeg / FFprobe availability
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "[WARN]  ffmpeg/ffprobe not detected in PATH!"
  echo "        Install on Ubuntu with: sudo apt update && sudo apt install -y ffmpeg"
else
  echo "[CHECK] FFmpeg : $(ffmpeg -version 2>/dev/null | head -n 1)"
fi
echo "[CHECK] Python : $("$VENV_PY" --version) (${VENV_PY})"

# Read STUDIO_HOST / STUDIO_PORT safely via python-dotenv (never executes arbitrary shell syntax)
eval "$("$VENV_PY" - <<'PYEOF'
import os, shlex
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(".env"), override=False)
host = os.getenv("STUDIO_HOST", "0.0.0.0").strip() or "0.0.0.0"
port = os.getenv("STUDIO_PORT", "8765").strip() or "8765"
print(f"ENV_HOST={shlex.quote(host)}")
print(f"ENV_PORT={shlex.quote(port)}")
PYEOF
)"

HOST="${CLI_HOST:-$ENV_HOST}"
PORT="${CLI_PORT:-$ENV_PORT}"
export STUDIO_HOST="$HOST"
export STUDIO_PORT="$PORT"

# Discover LAN IPv4 addresses for Android browser access
LAN_URL="$("$VENV_PY" - "$PORT" <<'PYEOF'
import sys
from app.main import get_lan_urls
urls = get_lan_urls(int(sys.argv[1]))
print(urls[0] if urls else "")
PYEOF
)"

echo ""
echo "[LAUNCH] Starting AvianAutoStudio Control Center:"
echo "         Local Browser  : http://127.0.0.1:${PORT}"
if [[ -n "$LAN_URL" ]]; then
  echo "         Android LAN    : ${LAN_URL}"
fi
echo "         Firewall hint  : If UFW is active, run: sudo ufw allow ${PORT}/tcp"
echo "         Press CTRL+C to stop the server cleanly."
echo ""

# Open desktop browser only if GUI display is active and xdg-open is installed
if [[ "$OPEN_BROWSER" -eq 1 && ( -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ) ]] && command -v xdg-open >/dev/null 2>&1; then
  (
    sleep 2.5
    xdg-open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true
  ) &
fi

exec "$VENV_PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
