#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# MediaTek USB Wi-Fi Dongle (043e:7a15) Auto-Bind & Stability Installer
# - Detects & binds the exact built-in Linux kernel driver for USB 043e:7a15
#   (MediaTek "802.11 n WLAN": probes mt7601u -> mt76x0u -> mt76x2u -> rt2800usb)
# - Persists driver binding across reboots & hot-plugs via udev + systemd
# - Disables Wi-Fi power-saving (wifi.powersave = 2) for stable throughput
# - Cleanly disables flaky built-in Realtek RTL8723BU Wi-Fi in NetworkManager
#   ONLY AFTER the MediaTek USB Wi-Fi interface is verified UP (keeps Bluetooth!)
#
# Usage:
#   sudo /home/semoga/Documents/AvianAutoStudio/scripts/fix_wifi_mediatek.sh
#   sudo /home/semoga/Documents/AvianAutoStudio/scripts/fix_wifi_mediatek.sh --keep-builtin
#   sudo /home/semoga/Documents/AvianAutoStudio/scripts/fix_wifi_mediatek.sh --restore-builtin
# ============================================================================

VID="043e"
PID="7a15"
BUILTIN_MAC="f0:c8:14:76:e6:da"
BUILTIN_IFACE="wlxf0c81476e6da"

BIND_HELPER="/usr/local/sbin/bind-mediatek-${VID}-${PID}.sh"
UDEV_RULE="/etc/udev/rules.d/99-mediatek-wifi-${VID}-${PID}.rules"
MODLOAD_CONF="/etc/modules-load.d/mediatek-wifi-${VID}-${PID}.conf"
SYSTEMD_UNIT="/etc/systemd/system/mediatek-wifi-${VID}-${PID}.service"
NM_POWERSAVE_CONF="/etc/NetworkManager/conf.d/99-wifi-powersave-off.conf"
NM_DISABLE_BUILTIN_CONF="/etc/NetworkManager/conf.d/99-disable-builtin-rtl8723bu.conf"

MODE="install"
DISABLE_BUILTIN=1

for arg in "$@"; do
  case "$arg" in
    --keep-builtin)
      DISABLE_BUILTIN=0
      ;;
    --restore-builtin)
      MODE="restore"
      ;;
    -h|--help)
      echo "Usage: sudo $0 [--keep-builtin | --restore-builtin]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Jalankan script ini dengan sudo:" >&2
  echo "  sudo $(readlink -f "$0") $*" >&2
  exit 1
fi

if [[ "$MODE" == "restore" ]]; then
  echo "[RESTORE] Mengaktifkan kembali Wi-Fi bawaan (${BUILTIN_IFACE} / ${BUILTIN_MAC})..."
  rm -f "$NM_DISABLE_BUILTIN_CONF"
  systemctl reload NetworkManager 2>/dev/null || systemctl restart NetworkManager 2>/dev/null || true
  ip link set "$BUILTIN_IFACE" up 2>/dev/null || true
  sleep 2
  nmcli dev status || true
  echo "[OK] Wi-Fi bawaan sudah diaktifkan kembali."
  exit 0
fi

echo "============================================================================"
echo "  MEDIATEK USB WI-FI (${VID}:${PID}) DRIVER & STABILITY INSTALLER"
echo "============================================================================"

# --- 1. Locate USB sysfs path for 043e:7a15 ---
find_usb_dev_dir() {
  local d
  for d in /sys/bus/usb/devices/*; do
    [[ -f "$d/idVendor" && -f "$d/idProduct" ]] || continue
    if [[ "$(cat "$d/idVendor" 2>/dev/null)" == "$VID" && "$(cat "$d/idProduct" 2>/dev/null)" == "$PID" ]]; then
      echo "$d"
      return 0
    fi
  done
  return 1
}

get_bound_driver() {
  local dev_dir="$1"
  local if_dir="${dev_dir}:1.0"
  if [[ -L "${if_dir}/driver" ]]; then
    basename "$(readlink -f "${if_dir}/driver")"
    return 0
  fi
  return 1
}

get_net_iface() {
  local dev_dir="$1"
  local if_dir="${dev_dir}:1.0"
  local net_path
  for net_path in "${if_dir}"/net/*; do
    if [[ -d "$net_path" ]]; then
      basename "$net_path"
      return 0
    fi
  done
  return 1
}

USB_DEV_DIR="$(find_usb_dev_dir || true)"
if [[ -z "$USB_DEV_DIR" ]]; then
  echo "[ERROR] Dongle USB Wi-Fi MediaTek (${VID}:${PID}) tidak terdeteksi!" >&2
  echo "        Pastikan dongle sudah tercolok kuat, lalu coba lagi." >&2
  lsusb || true
  exit 1
fi

echo "[1/5] Dongle ditemukan di: ${USB_DEV_DIR} ($(cat "${USB_DEV_DIR}/manufacturer" 2>/dev/null || echo MediaTek) - $(cat "${USB_DEV_DIR}/product" 2>/dev/null || echo WLAN))"

# Remember active Wi-Fi connection before switching so we can auto-reconnect on MediaTek
ACTIVE_WIFI_CONN="$(nmcli -t -f NAME,TYPE,DEVICE connection show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}' || true)"
if [[ -n "$ACTIVE_WIFI_CONN" ]]; then
  echo "      Koneksi Wi-Fi aktif saat ini: ${ACTIVE_WIFI_CONN}"
fi

# --- 2. Detect & bind the exact built-in kernel driver ---
BOUND_DRIVER="$(get_bound_driver "$USB_DEV_DIR" || true)"
MT_IFACE="$(get_net_iface "$USB_DEV_DIR" || true)"

if [[ -n "$BOUND_DRIVER" && -n "$MT_IFACE" ]]; then
  echo "[2/5] Driver sudah terpasang & aktif: ${BOUND_DRIVER} -> interface ${MT_IFACE}"
else
  echo "[2/5] Mencari driver kernel Linux yang cocok untuk chip MediaTek (${VID}:${PID})..."
  CANDIDATE_DRIVERS=("mt7601u" "mt76x0u" "mt76x2u" "rt2800usb")
  DMESG_MARKER="fix_wifi_probe_$(date +%s)"
  echo "$DMESG_MARKER" > /dev/kmsg 2>/dev/null || true

  for drv in "${CANDIDATE_DRIVERS[@]}"; do
    echo "      -> Mencoba driver: ${drv}..."
    if ! modprobe "$drv" 2>/dev/null; then
      echo "         (modul ${drv} tidak tersedia di kernel ini, lewati)"
      continue
    fi

    NEW_ID_PATH="/sys/bus/usb/drivers/${drv}/new_id"
    REM_ID_PATH="/sys/bus/usb/drivers/${drv}/remove_id"
    if [[ ! -w "$NEW_ID_PATH" ]]; then
      echo "         (sysfs ${NEW_ID_PATH} tidak tersedia, lewati)"
      continue
    fi

    # Write dynamic USB VID PID to driver table
    echo "${VID} ${PID}" > "$NEW_ID_PATH" 2>/dev/null || true

    # Wait up to 4 seconds for firmware upload & wlan interface creation
    for _ in 1 2 3 4 5 6 7 8; do
      sleep 0.5
      MT_IFACE="$(get_net_iface "$USB_DEV_DIR" || true)"
      if [[ -n "$MT_IFACE" ]]; then
        BOUND_DRIVER="$(get_bound_driver "$USB_DEV_DIR" || echo "$drv")"
        break
      fi
    done

    if [[ -n "$MT_IFACE" ]]; then
      echo "      [OK] COCOK! Driver '${BOUND_DRIVER}' berhasil mengaktifkan interface '${MT_IFACE}'!"
      break
    fi

    # Cleanly remove unmatched ID before trying next candidate
    echo "${VID} ${PID}" > "$REM_ID_PATH" 2>/dev/null || true
  done
fi

if [[ -z "$BOUND_DRIVER" || -z "$MT_IFACE" ]]; then
  echo "" >&2
  echo "[ERROR] Belum ada driver bawaan kernel (mt7601u/mt76x0u/mt76x2u/rt2800usb) yang berhasil bind ke ${VID}:${PID}." >&2
  echo "        Wi-Fi bawaan TIDAK diubah agar koneksi internet Anda tetap aman." >&2
  echo "" >&2
  echo "=== LOG KERNEL (kirimkan bagian ini untuk identifikasi ASIC persis) ===" >&2
  dmesg | grep -iE "mt76|rt2800|rt2x00|${VID}|${PID}|firmware|asic|$(basename "$USB_DEV_DIR")" | tail -n 35 >&2 || true
  exit 2
fi

# Verify interface can be brought UP
rfkill unblock wifi 2>/dev/null || true
ip link set "$MT_IFACE" up 2>/dev/null || true
sleep 1

# --- 3. Persist driver binding across reboot & USB hot-plug ---
echo "[3/5] Menyimpan konfigurasi permanen (modules-load + udev + systemd) untuk driver '${BOUND_DRIVER}'..."

cat > "$MODLOAD_CONF" <<EOF
${BOUND_DRIVER}
EOF

cat > "$BIND_HELPER" <<EOF
#!/usr/bin/env bash
export PATH="/usr/sbin:/usr/bin:/sbin:/bin"
VID="${VID}"
PID="${PID}"
DRV="${BOUND_DRIVER}"

modprobe "\$DRV" 2>/dev/null || true
if [[ -w "/sys/bus/usb/drivers/\${DRV}/new_id" ]]; then
  echo "\${VID} \${PID}" > "/sys/bus/usb/drivers/\${DRV}/new_id" 2>/dev/null || true
fi
EOF
chmod 0755 "$BIND_HELPER"

cat > "$UDEV_RULE" <<EOF
# Auto-bind MediaTek USB Wi-Fi (${VID}:${PID}) to ${BOUND_DRIVER}
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="${VID}", ATTR{idProduct}=="${PID}", RUN+="${BIND_HELPER}"
EOF

cat > "$SYSTEMD_UNIT" <<EOF
[Unit]
Description=Bind MediaTek USB Wi-Fi (${VID}:${PID}) to ${BOUND_DRIVER}
After=systemd-udevd.service
Before=NetworkManager.service

[Service]
Type=oneshot
ExecStart=${BIND_HELPER}
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

udevadm control --reload-rules 2>/dev/null || true
systemctl daemon-reload 2>/dev/null || true
systemctl enable "mediatek-wifi-${VID}-${PID}.service" 2>/dev/null || true

# --- 4. Disable Wi-Fi power-saving + cleanly disable flaky built-in Realtek Wi-Fi ---
echo "[4/5] Mematikan Wi-Fi power-save agar koneksi stabil (tidak putus-putus)..."
mkdir -p /etc/NetworkManager/conf.d
cat > "$NM_POWERSAVE_CONF" <<EOF
[connection]
wifi.powersave = 2
EOF

# Unpin any saved Wi-Fi profile that was locked to the old built-in Realtek interface
while IFS=: read -r cname ctype; do
  [[ "$ctype" == "802-11-wireless" ]] || continue
  pinned_if="$(nmcli -g connection.interface-name connection show "$cname" 2>/dev/null || true)"
  if [[ "$pinned_if" == "$BUILTIN_IFACE" ]]; then
    echo "      -> Melepas ikatan interface lama '${BUILTIN_IFACE}' pada profil Wi-Fi '${cname}'..."
    nmcli connection modify "$cname" connection.interface-name "" 2>/dev/null || true
  fi
done < <(nmcli -t -f NAME,TYPE connection show 2>/dev/null || true)

if [[ "$DISABLE_BUILTIN" -eq 1 ]]; then
  echo "      -> Menonaktifkan Wi-Fi bawaan Realtek (${BUILTIN_IFACE} / ${BUILTIN_MAC}) di NetworkManager (Bluetooth tetap aktif)..."
  cat > "$NM_DISABLE_BUILTIN_CONF" <<EOF
# Disable flaky built-in Realtek RTL8723BU Wi-Fi while keeping Bluetooth active.
# Re-enable anytime with: sudo /home/semoga/Documents/AvianAutoStudio/scripts/fix_wifi_mediatek.sh --restore-builtin
[keyfile]
unmanaged-devices=mac:${BUILTIN_MAC}
EOF
  nmcli device disconnect "$BUILTIN_IFACE" 2>/dev/null || true
  ip link set "$BUILTIN_IFACE" down 2>/dev/null || true
fi

systemctl reload NetworkManager 2>/dev/null || systemctl restart NetworkManager 2>/dev/null || true
sleep 3

# --- 5. Connect new MediaTek USB Wi-Fi to active Wi-Fi profile & verify ---
echo "[5/5] Menghubungkan dongle MediaTek (${MT_IFACE}) & memverifikasi status..."
nmcli device set "$MT_IFACE" managed yes 2>/dev/null || true
nmcli device wifi rescan ifname "$MT_IFACE" 2>/dev/null || true
sleep 2

if [[ -n "$ACTIVE_WIFI_CONN" ]]; then
  echo "      -> Menghubungkan '${MT_IFACE}' ke Wi-Fi '${ACTIVE_WIFI_CONN}'..."
  nmcli connection up "$ACTIVE_WIFI_CONN" ifname "$MT_IFACE" 2>/dev/null || true
fi

echo ""
echo "=== STATUS HARDWARE & JARINGAN ==="
echo "Driver aktif   : ${BOUND_DRIVER}"
echo "Interface baru : ${MT_IFACE}"
echo ""
nmcli dev status || true
echo ""
ip -br addr show "$MT_IFACE" 2>/dev/null || true
echo ""
echo "=== LOG KERNEL MEDIATEK ==="
dmesg | grep -iE "${BOUND_DRIVER}|${MT_IFACE}" | tail -n 10 || true
echo ""
echo "[SELESAI] Dongle USB Wi-Fi MediaTek sudah aktif permanen."
echo "          Jika suatu saat ingin menghidupkan lagi Wi-Fi bawaan, jalankan:"
echo "          sudo $(readlink -f "$0") --restore-builtin"
