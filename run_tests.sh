#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AvianAutoStudio — Ubuntu Verification & Pytest Suite Runner
# ============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:$PATH"
export AVIAN_TEST_RUNNER=1

REINSTALL=0
if [[ "${1:-}" == "--reinstall" ]]; then
  REINSTALL=1
fi

echo "============================================================================"
echo "  AVIAN AUTO STUDIO // UBUNTU VERIFICATION & TEST SUITE"
echo "============================================================================"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "[SETUP] .venv not found. Bootstrapping Python 3.12 virtualenv..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "${AVIAN_PYTHON_VERSION:-3.12}" --seed "$SCRIPT_DIR/.venv"
  else
    "$SCRIPT_DIR/install_ubuntu.sh" --user-only --skip-tests --no-deno
  fi
fi

echo "[CHECK] Using virtualenv Python: $("$VENV_PY" --version) (${VENV_PY})"

if [[ "$REINSTALL" -eq 1 ]] || ! "$VENV_PY" -c "import fastapi, uvicorn, websockets, google.genai, yt_dlp, PIL, imagehash, faster_whisper, edge_tts, kokoro_onnx, soundfile, numpy, pydantic, aiofiles, dotenv, httpx, pytest" >/dev/null 2>&1; then
  echo ""
  echo "[1/3] Installing dependencies from requirements.txt ..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -r "$SCRIPT_DIR/requirements.txt"
  else
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"
  fi
else
  echo ""
  echo "[1/3] All Python dependencies already installed in .venv."
fi

echo ""
echo "[2/3] Running verify_studio.py (py_compile + SQLite + 160 species + FastAPI boot)..."
"$VENV_PY" "$SCRIPT_DIR/verify_studio.py"

echo ""
echo "[3/3] Running pytest suite (tests/test_studio.py)..."
"$VENV_PY" -m pytest -v "$SCRIPT_DIR/tests/test_studio.py"

echo ""
echo "[PASS] ALL UBUNTU VERIFICATIONS AND TESTS PASSED!"
