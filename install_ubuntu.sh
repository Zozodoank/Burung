#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AvianAutoStudio — Ubuntu 22.04 LTS through 26.04 LTS Installer
# Installs system prerequisites (FFmpeg, audio/font libs, VA-API drivers),
# provisions an isolated Python 3.12 virtualenv via uv (immune to Ubuntu 22.04
# Python 3.10 age, Ubuntu 24.04+ PEP 668, and Ubuntu 26.04 Python 3.14 limits),
# installs Deno JS runtime for yt-dlp 1080p/4K formats, and runs verification.
# ============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:$PATH"

TARGET_PYTHON="${AVIAN_PYTHON_VERSION:-3.12}"
SKIP_APT=0
SKIP_TESTS=0
INSTALL_DENO=1

usage() {
  cat <<'EOF'
Usage: ./install_ubuntu.sh [OPTIONS]

Options:
  --skip-apt, --user-only   Skip sudo apt-get system package installation (user-space setup only)
  --skip-tests              Skip running ./run_tests.sh after installation
  --no-deno                 Skip automatic Deno JS runtime installation
  --python <version>        Python version for .venv via uv (default: 3.12; supported: 3.11-3.13)
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-apt|--user-only)
      SKIP_APT=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --no-deno)
      INSTALL_DENO=0
      shift
      ;;
    --python)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --python requires a version argument (e.g. 3.12)" >&2
        exit 1
      fi
      TARGET_PYTHON="$2"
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
echo "  AVIAN AUTO STUDIO // UBUNTU 22.04 - 26.04 INSTALLER"
echo "============================================================================"

# --- Detect OS & architecture ---
OS_ID="unknown"
OS_VERSION="unknown"
OS_PRETTY="$(uname -srm)"
if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  OS_ID="${ID:-unknown}"
  OS_VERSION="${VERSION_ID:-unknown}"
  OS_PRETTY="${PRETTY_NAME:-$OS_PRETTY}"
fi
ARCH="$(uname -m)"
echo "[INFO] Host OS     : ${OS_PRETTY} (${ARCH})"
echo "[INFO] Project dir : ${SCRIPT_DIR}"

if [[ "$OS_ID" == "ubuntu" ]]; then
  MAJOR_VER="${OS_VERSION%%.*}"
  if [[ "$MAJOR_VER" =~ ^[0-9]+$ ]] && (( MAJOR_VER < 22 || MAJOR_VER > 26 )); then
    echo "[WARN] Ubuntu ${OS_VERSION} is outside the tested 22.04-26.04 range; continuing best-effort."
  fi
elif [[ "${ID_LIKE:-}" == *ubuntu* || "${ID_LIKE:-}" == *debian* ]]; then
  echo "[INFO] Detected Debian/Ubuntu-based distribution (${OS_ID} ${OS_VERSION})."
else
  echo "[WARN] Non-Ubuntu OS detected (${OS_ID}). System APT steps may require manual adjustment."
fi

# --- Resilient downloader (works even when curl is not yet installed) ---
download_url() {
  local url="$1"
  local dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 --connect-timeout 20 "$url" -o "$dest"
    return $?
  elif command -v wget >/dev/null 2>&1; then
    wget -q --tries=3 --timeout=25 -O "$dest" "$url"
    return $?
  elif command -v python3 >/dev/null 2>&1; then
    python3 - "$url" "$dest" <<'PYEOF'
import sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={"User-Agent": "AvianAutoStudio-UbuntuInstaller/2.2"})
with urllib.request.urlopen(req, timeout=60) as resp, open(sys.argv[2], "wb") as fh:
    while True:
        chunk = resp.read(131072)
        if not chunk:
            break
        fh.write(chunk)
PYEOF
    return $?
  fi
  return 1
}

apt_pkg_exists() {
  apt-cache show "$1" >/dev/null 2>&1
}

# --- Step 1: Ubuntu System Prerequisites via APT ---
echo ""
echo "[STEP 1/4] Checking Ubuntu system packages (FFmpeg, audio libs, fonts, VA-API)..."

RECOMMENDED_APT_PKGS=(
  ffmpeg
  ca-certificates
  curl
  wget
  unzip
  libsndfile1
  espeak-ng
  libespeak-ng1
  libgomp1
  fontconfig
  fonts-dejavu-core
)

if [[ "$SKIP_APT" -eq 1 ]]; then
  echo "[INFO] --skip-apt / --user-only enabled; skipping APT package installation."
else
  SUDO_CMD=""
  CAN_APT=1
  if [[ "$EUID" -eq 0 ]]; then
    SUDO_CMD=""
  elif command -v sudo >/dev/null 2>&1; then
    if sudo -n true 2>/dev/null || [[ -t 0 ]]; then
      SUDO_CMD="sudo"
    else
      echo "[WARN] Non-interactive shell without passwordless sudo; skipping APT step."
      CAN_APT=0
    fi
  else
    echo "[WARN] sudo not found and not running as root; skipping APT step."
    CAN_APT=0
  fi

  if [[ "$CAN_APT" -eq 1 ]] && command -v apt-get >/dev/null 2>&1; then
    echo "[APT]  Updating package index..."
    DEBIAN_FRONTEND=noninteractive $SUDO_CMD apt-get update -y

    if ! apt_pkg_exists ffmpeg && command -v add-apt-repository >/dev/null 2>&1; then
      echo "[APT]  Enabling Ubuntu 'universe' repository for ffmpeg..."
      DEBIAN_FRONTEND=noninteractive $SUDO_CMD add-apt-repository -y universe || true
      DEBIAN_FRONTEND=noninteractive $SUDO_CMD apt-get update -y
    fi

    APT_INSTALL=("${RECOMMENDED_APT_PKGS[@]}")

    # Liberation fonts (package name transitional between Ubuntu 22.04 and 24.04-26.04)
    if apt_pkg_exists fonts-liberation2; then
      APT_INSTALL+=(fonts-liberation2)
    elif apt_pkg_exists fonts-liberation; then
      APT_INSTALL+=(fonts-liberation)
    fi

    # Optional crisp documentary fonts & desktop xdg-open helper
    for opt_pkg in fonts-noto-core xdg-utils python3; do
      if apt_pkg_exists "$opt_pkg"; then
        APT_INSTALL+=("$opt_pkg")
      fi
    done

    # Auto-detect Intel / AMD GPU for Linux VA-API hardware encoding
    HAS_INTEL_GPU=0
    HAS_AMD_GPU=0
    for vendor_file in /sys/class/drm/card*/device/vendor; do
      [[ -r "$vendor_file" ]] || continue
      vendor_id="$(tr '[:upper:]' '[:lower:]' < "$vendor_file" 2>/dev/null || true)"
      case "$vendor_id" in
        *0x8086*) HAS_INTEL_GPU=1 ;;
        *0x1002*) HAS_AMD_GPU=1 ;;
      esac
    done
    if [[ "$HAS_INTEL_GPU" -eq 0 && "$HAS_AMD_GPU" -eq 0 ]] && command -v lspci >/dev/null 2>&1; then
      GPU_INFO="$(lspci 2>/dev/null | grep -iE 'vga|3d|display' || true)"
      if echo "$GPU_INFO" | grep -qi 'intel'; then HAS_INTEL_GPU=1; fi
      if echo "$GPU_INFO" | grep -qiE 'amd|ati|radeon'; then HAS_AMD_GPU=1; fi
    fi

    if [[ "$HAS_INTEL_GPU" -eq 1 ]]; then
      echo "[GPU]  Intel graphics detected — selecting Intel VA-API driver..."
      if apt_pkg_exists intel-media-va-driver-non-free; then
        APT_INSTALL+=(intel-media-va-driver-non-free)
      elif apt_pkg_exists intel-media-va-driver; then
        APT_INSTALL+=(intel-media-va-driver)
      fi
      if apt_pkg_exists vainfo; then
        APT_INSTALL+=(vainfo)
      fi
    fi

    if [[ "$HAS_AMD_GPU" -eq 1 ]]; then
      echo "[GPU]  AMD graphics detected — selecting Mesa VA-API driver..."
      if apt_pkg_exists mesa-va-drivers; then
        APT_INSTALL+=(mesa-va-drivers)
      fi
      if apt_pkg_exists vainfo; then
        APT_INSTALL+=(vainfo)
      fi
    fi

    echo "[APT]  Installing: ${APT_INSTALL[*]}"
    DEBIAN_FRONTEND=noninteractive $SUDO_CMD apt-get install -y --no-install-recommends "${APT_INSTALL[@]}"

    # Refresh fontconfig cache so FFmpeg libass sees all newly installed fonts immediately
    if command -v fc-cache >/dev/null 2>&1; then
      fc-cache -f >/dev/null 2>&1 || true
    fi

    # Grant GPU DRM render node permissions for VA-API encoding when /dev/dri/renderD* exists
    TARGET_USER="${SUDO_USER:-$USER}"
    if [[ -n "$TARGET_USER" && "$TARGET_USER" != "root" ]] && compgen -G "/dev/dri/renderD*" >/dev/null 2>&1; then
      NEED_GROUPS=()
      for grp in render video; do
        if getent group "$grp" >/dev/null 2>&1 && ! id -nG "$TARGET_USER" 2>/dev/null | tr ' ' '\n' | grep -qx "$grp"; then
          NEED_GROUPS+=("$grp")
        fi
      done
      if [[ "${#NEED_GROUPS[@]}" -gt 0 ]]; then
        GRP_CSV="$(IFS=,; echo "${NEED_GROUPS[*]}")"
        echo "[GPU]  Adding user '${TARGET_USER}' to group(s): ${GRP_CSV} for VA-API hardware encoding..."
        $SUDO_CMD usermod -aG "$GRP_CSV" "$TARGET_USER" || true
        echo "[NOTE] Log out and log back in (or reboot) for '${GRP_CSV}' GPU permissions to activate."
      fi
    fi
  fi
fi

# Fallback: if ffmpeg/ffprobe are still missing (e.g. --user-only without sudo), install portable FFmpeg 8.1 GPL into ~/.local/bin
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  FF_ARCH=""
  case "$ARCH" in
    x86_64|amd64) FF_ARCH="linux64" ;;
    aarch64|arm64) FF_ARCH="linuxarm64" ;;
  esac
  if [[ -n "$FF_ARCH" ]]; then
    echo "[SETUP] System ffmpeg not found; installing portable FFmpeg 8.1 GPL (${FF_ARCH}) into ~/.local/bin ..."
    mkdir -p "$HOME/.local/bin"
    TMP_FF_DIR="$(mktemp -d)"
    FF_URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-${FF_ARCH}-gpl-8.1.tar.xz"
    if download_url "$FF_URL" "$TMP_FF_DIR/ffmpeg.tar.xz" && tar -xf "$TMP_FF_DIR/ffmpeg.tar.xz" -C "$TMP_FF_DIR"; then
      cp "$TMP_FF_DIR"/ffmpeg-*/bin/ffmpeg "$HOME/.local/bin/ffmpeg"
      cp "$TMP_FF_DIR"/ffmpeg-*/bin/ffprobe "$HOME/.local/bin/ffprobe"
      chmod +x "$HOME/.local/bin/ffmpeg" "$HOME/.local/bin/ffprobe"
      export PATH="$HOME/.local/bin:$PATH"
    fi
    rm -rf "$TMP_FF_DIR"
  fi
fi

# Report clearly if ffmpeg/ffprobe are still missing
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "[WARN] ffmpeg / ffprobe not currently installed in PATH."
  echo "       Run the following command on Ubuntu before starting production batches:"
  echo "         sudo apt update && sudo apt install -y ffmpeg libsndfile1 espeak-ng libespeak-ng1 libgomp1 fontconfig fonts-dejavu-core fonts-liberation2"
else
  echo "[OK]   FFmpeg detected: $(ffmpeg -version 2>/dev/null | head -n 1)"
fi

# --- Step 2: Provision Python 3.12 + .venv via uv (Ubuntu 22.04 - 26.04 safe) ---
echo ""
echo "[STEP 2/4] Setting up isolated Python ${TARGET_PYTHON} virtual environment (.venv)..."

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi
  echo "[SETUP] Installing uv (fast standalone Python manager) into ~/.local/bin ..."
  local tmp_uv
  tmp_uv="$(mktemp)"
  if download_url "https://astral.sh/uv/install.sh" "$tmp_uv"; then
    env UV_NO_MODIFY_PATH=1 sh "$tmp_uv" >/dev/null
    rm -f "$tmp_uv"
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 && return 0
  else
    rm -f "$tmp_uv"
  fi
  return 1
}

VENV_PY="$SCRIPT_DIR/.venv/bin/python"

venv_python_compatible() {
  [[ -x "$VENV_PY" ]] || return 1
  "$VENV_PY" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)' >/dev/null 2>&1
}

if ensure_uv; then
  echo "[OK]   Using uv: $(uv --version)"
  if venv_python_compatible; then
    echo "[OK]   Existing .venv uses compatible $("$VENV_PY" --version)"
  else
    if [[ -d "$SCRIPT_DIR/.venv" ]]; then
      echo "[INFO] Recreating .venv with Python ${TARGET_PYTHON} for full Ubuntu 22-26 wheel compatibility..."
      uv venv --python "$TARGET_PYTHON" --seed --clear "$SCRIPT_DIR/.venv"
    else
      echo "[SETUP] Creating .venv with managed Python ${TARGET_PYTHON}..."
      uv venv --python "$TARGET_PYTHON" --seed "$SCRIPT_DIR/.venv"
    fi
  fi
  echo "[SETUP] Installing Python dependencies from requirements.txt via uv..."
  uv pip install --python "$VENV_PY" -r "$SCRIPT_DIR/requirements.txt"
else
  echo "[WARN] Could not install uv; falling back to system Python 3.11-3.13..."
  SYS_PY=""
  for cand in python3.12 python3.13 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)' >/dev/null 2>&1; then
        SYS_PY="$(command -v "$cand")"
        break
      fi
    fi
  done
  if [[ -z "$SYS_PY" ]]; then
    echo "[ERROR] No compatible Python (3.10-3.13) found and uv could not be downloaded." >&2
    echo "        Note: Ubuntu 26.04 defaults to Python 3.14 which is not yet supported by kokoro-onnx (<3.14)." >&2
    echo "        Install uv (https://docs.astral.sh/uv/) or Python 3.12, then re-run ./install_ubuntu.sh." >&2
    exit 1
  fi
  echo "[INFO] Using system Python: $("$SYS_PY" --version) (${SYS_PY})"
  if [[ ! -x "$VENV_PY" ]]; then
    if ! "$SYS_PY" -m venv "$SCRIPT_DIR/.venv"; then
      echo "[ERROR] Failed to create .venv. Install venv module: sudo apt install -y python3-venv" >&2
      exit 1
    fi
  fi
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

echo "[OK]   Virtualenv ready: $("$VENV_PY" --version) (${VENV_PY})"

# --- Step 3: Ensure Deno/Node/Bun JS runtime for yt-dlp 1080p/4K streams ---
echo ""
echo "[STEP 3/4] Checking JavaScript runtime (Deno/Node/Bun) for yt-dlp 1080p/4K formats..."

has_js_runtime() {
  command -v deno >/dev/null 2>&1 && return 0
  command -v node >/dev/null 2>&1 && return 0
  command -v bun >/dev/null 2>&1 && return 0
  [[ -x "$HOME/.deno/bin/deno" ]] && return 0
  [[ -x "$HOME/.bun/bin/bun" ]] && return 0
  return 1
}

if has_js_runtime; then
  if command -v deno >/dev/null 2>&1; then
    echo "[OK]   Deno detected: $(deno --version 2>/dev/null | head -n 1)"
  elif command -v node >/dev/null 2>&1; then
    echo "[OK]   Node.js detected: $(node --version 2>/dev/null)"
  elif command -v bun >/dev/null 2>&1; then
    echo "[OK]   Bun detected: $(bun --version 2>/dev/null)"
  fi
elif [[ "$INSTALL_DENO" -eq 0 ]]; then
  echo "[INFO] --no-deno specified; skipping Deno installation."
else
  DENO_TARGET=""
  case "$ARCH" in
    x86_64|amd64) DENO_TARGET="x86_64-unknown-linux-gnu" ;;
    aarch64|arm64) DENO_TARGET="aarch64-unknown-linux-gnu" ;;
  esac

  if [[ -n "$DENO_TARGET" ]]; then
    echo "[SETUP] Installing Deno (${DENO_TARGET}) into ~/.deno/bin/deno ..."
    mkdir -p "$HOME/.deno/bin"
    TMP_DENO_ZIP="$(mktemp --suffix=.zip)"
    DENO_URL="https://github.com/denoland/deno/releases/latest/download/deno-${DENO_TARGET}.zip"
    if download_url "$DENO_URL" "$TMP_DENO_ZIP"; then
      if command -v unzip >/dev/null 2>&1; then
        unzip -oq "$TMP_DENO_ZIP" -d "$HOME/.deno/bin"
      else
        "$VENV_PY" -m zipfile -e "$TMP_DENO_ZIP" "$HOME/.deno/bin"
      fi
      chmod +x "$HOME/.deno/bin/deno"
      rm -f "$TMP_DENO_ZIP"
      echo "[OK]   Deno installed: $("$HOME/.deno/bin/deno" --version 2>/dev/null | head -n 1)"
    else
      rm -f "$TMP_DENO_ZIP"
      echo "[WARN] Failed to download Deno release; yt-dlp will fall back to Node.js or <=720p streams."
    fi
  else
    echo "[WARN] Unsupported architecture '${ARCH}' for automatic Deno download; install Node.js manually."
  fi
fi

# --- Step 4: Bootstrap .env, Firewall note, & Verification ---
echo ""
echo "[STEP 4/4] Finalizing configuration..."

if [[ ! -f "$SCRIPT_DIR/.env" && -f "$SCRIPT_DIR/.env.example" ]]; then
  cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
  echo "[SETUP] Created .env from .env.example — remember to add your GEMINI_API_KEY in .env."
else
  echo "[OK]   .env already present."
fi

if command -v ufw >/dev/null 2>&1; then
  UFW_STATUS="$(ufw status 2>/dev/null || true)"
  if echo "$UFW_STATUS" | grep -qi "Status: active" && ! echo "$UFW_STATUS" | grep -q "8765"; then
    echo "[NOTE] UFW firewall is active. To access the dashboard from Android on LAN, run:"
    echo "         sudo ufw allow 8765/tcp"
  fi
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo ""
  echo "[DONE] Installation complete. Running ./run_tests.sh ..."
  exec "$SCRIPT_DIR/run_tests.sh"
else
  echo ""
  echo "[DONE] Installation complete! Launch with: ./start_studio.sh"
fi
