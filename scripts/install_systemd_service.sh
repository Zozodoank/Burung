#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AvianAutoStudio — Ubuntu systemd User Service Installer (Ubuntu 22.04-26.04)
# Keeps the server running cleanly in the background with automatic restart.
# ============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SERVICE_NAME="avian-auto-studio.service"
SERVICE_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SERVICE_FILE="${SERVICE_DIR}/${SERVICE_NAME}"

DRY_RUN=0
UNINSTALL=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help)
      echo "Usage: ./scripts/install_systemd_service.sh [--dry-run | --uninstall]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$UNINSTALL" -eq 1 ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user disable --now "$SERVICE_NAME" 2>/dev/null || true
  fi
  rm -f "$SERVICE_FILE"
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
  fi
  echo "[OK] Removed ${SERVICE_FILE}"
  exit 0
fi

UNIT_CONTENT="[Unit]
Description=AvianAutoStudio 1440p Smart Router Control Center
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_DIR}
Environment=PATH=${HOME}/.local/bin:${HOME}/.deno/bin:${HOME}/.bun/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin
Environment=PYTHONUNBUFFERED=1
ExecStart=${PROJECT_DIR}/start_studio.sh --no-browser
Restart=on-failure
RestartSec=5
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=default.target
"

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf "%s" "$UNIT_CONTENT"
  exit 0
fi

mkdir -p "$SERVICE_DIR"
printf "%s" "$UNIT_CONTENT" > "$SERVICE_FILE"
echo "[OK] Wrote systemd user service: ${SERVICE_FILE}"

if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
  systemctl --user daemon-reload
  systemctl --user enable --now "$SERVICE_NAME"
  echo "[OK] Enabled and started ${SERVICE_NAME}."
  echo "     Status : systemctl --user status ${SERVICE_NAME}"
  echo "     Logs   : journalctl --user -u ${SERVICE_NAME} -f"
  echo "     Boot   : sudo loginctl enable-linger ${USER}   (optional: keep running after logout)"
else
  echo "[INFO] systemd --user session bus is not active in this shell."
  echo "       Enable later from a normal Ubuntu login shell:"
  echo "         systemctl --user daemon-reload && systemctl --user enable --now ${SERVICE_NAME}"
fi
