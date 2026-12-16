#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Fix Audio Ubuntu 22.04 — Intel GeminiLake (8086:3198) + Everest ES8336/ES8316
# (Axioo SlimBook 14A / board CG14D01 & laptop sejenis dengan kernel HWE 6.8)
#
# Penyebab yang diperbaiki:
#   1. Kernel 6.8 meminta intel/sof/sof-glk.ri & intel/sof-tplg/sof-glk-es8336-ssp2.tplg
#      yang belum ada di firmware-sof-signed 2.0 bawaan Ubuntu 22.04 (err: -2).
#   2. alsa-ucm-conf 1.2.6.3 bawaan Ubuntu 22.04 belum punya profil UCM2 sof-essx8336
#      (dan libasound2 1.2.6.1 hanya mendukung hingga Syntax 4).
# ============================================================================

SOF_VERSION="v2026.09.2"
SOF_TARBALL="sof-bin-2026.09.2.tar.gz"
SOF_URL="https://github.com/thesofproject/sof-bin/releases/download/${SOF_VERSION}/${SOF_TARBALL}"
MODPROBE_FILE="/etc/modprobe.d/sof-es8336-quirk.conf"

QUIRK_VAL=""
CLEAR_QUIRK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quirk)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --quirk butuh nilai hex, contoh: --quirk 0x42" >&2
        exit 1
      fi
      QUIRK_VAL="$2"
      shift 2
      ;;
    --clear-quirk)
      CLEAR_QUIRK=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Pemakaian: sudo ./scripts/fix_audio_es8336.sh [OPSI]

Opsi:
  --quirk <hex>   Setel quirk modul snd_soc_sof_es8336 (misal: 0x02, 0x42, 0x82, 0x22)
                  Gunakan hanya jika soundcard sudah muncul tapi speaker/jack masih bisu.
  --clear-quirk   Hapus konfigurasi quirk kustom (/etc/modprobe.d/sof-es8336-quirk.conf)
  -h, --help      Tampilkan bantuan ini
EOF
      exit 0
      ;;
    *)
      echo "[ERROR] Opsi tidak dikenal: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$EUID" -ne 0 ]]; then
  echo "[INFO] Membutuhkan hak akses sudo..."
  exec sudo "$0" "$@"
fi

TARGET_USER="${SUDO_USER:-}"

echo "============================================================================"
echo "  FIX AUDIO UBUNTU 22.04 // INTEL GEMINILAKE + ES8336 (SOF + UCM2 Syntax 4)"
echo "============================================================================"

# --- Mode quirk-only bila diminta ---
if [[ "$CLEAR_QUIRK" -eq 1 ]]; then
  rm -f "$MODPROBE_FILE"
  echo "[OK] Menghapus ${MODPROBE_FILE}"
fi

if [[ -n "$QUIRK_VAL" ]]; then
  echo "options snd_soc_sof_es8336 quirk=${QUIRK_VAL}" > "$MODPROBE_FILE"
  echo "[OK] Menyimpan ${MODPROBE_FILE}: options snd_soc_sof_es8336 quirk=${QUIRK_VAL}"
fi

# --- 1. Backup firmware lama ---
BACKUP_DIR="/var/backups/sof-audio-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"
if [[ -d /lib/firmware/intel/sof ]]; then
  cp -a /lib/firmware/intel/sof "$BACKUP_DIR/sof"
fi
if [[ -d /lib/firmware/intel/sof-tplg ]]; then
  cp -a /lib/firmware/intel/sof-tplg "$BACKUP_DIR/sof-tplg"
fi
echo "[1/4] Backup firmware SOF lama disimpan di: ${BACKUP_DIR}"

# --- 2. Unduh & pasang firmware + topology resmi thesofproject/sof-bin ---
echo "[2/4] Mengunduh SOF resmi ${SOF_VERSION} (sof-glk.ri & sof-glk-es8336-ssp2.tplg)..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if command -v wget >/dev/null 2>&1; then
  wget -q --show-progress=off -O "$TMP_DIR/$SOF_TARBALL" "$SOF_URL"
elif command -v curl >/dev/null 2>&1; then
  curl -fsSL -o "$TMP_DIR/$SOF_TARBALL" "$SOF_URL"
else
  python3 - "$SOF_URL" "$TMP_DIR/$SOF_TARBALL" <<'PYEOF'
import sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={"User-Agent": "FixAudioSOF/1.0"})
with urllib.request.urlopen(req, timeout=60) as r, open(sys.argv[2], "wb") as f:
    f.write(r.read())
PYEOF
fi

tar -xzf "$TMP_DIR/$SOF_TARBALL" -C "$TMP_DIR"
SOF_EXTRACTED="$(find "$TMP_DIR" -maxdepth 1 -type d -name 'sof-bin-*' | head -n 1)"

if [[ ! -f "${SOF_EXTRACTED}/sof-tplg/sof-glk-es8336-ssp2.tplg" ]]; then
  echo "[ERROR] sof-glk-es8336-ssp2.tplg tidak ditemukan di arsip SOF!" >&2
  exit 1
fi

mkdir -p /lib/firmware/intel/sof/intel-signed /lib/firmware/intel/sof-tplg
if [[ -f "${SOF_EXTRACTED}/sof/intel-signed/sof-glk.ri" ]]; then
  cp -f "${SOF_EXTRACTED}/sof/intel-signed/sof-glk.ri" /lib/firmware/intel/sof/intel-signed/sof-glk.ri
  ln -sf intel-signed/sof-glk.ri /lib/firmware/intel/sof/sof-glk.ri
elif [[ -f "${SOF_EXTRACTED}/sof/sof-glk.ri" ]]; then
  cp -f "${SOF_EXTRACTED}/sof/sof-glk.ri" /lib/firmware/intel/sof/sof-glk.ri
fi

cp -f "${SOF_EXTRACTED}/sof-tplg"/sof-glk-es8336*.tplg /lib/firmware/intel/sof-tplg/
echo "[OK]  Terpasang: /lib/firmware/intel/sof/sof-glk.ri & sof-glk-es8336*.tplg"

# --- 3. Pasang profil ALSA UCM2 sof-essx8336 versi Syntax 4 (kompatibel Ubuntu 22.04 libasound2 1.2.6) ---
echo "[3/4] Memasang profil ALSA UCM2 sof-essx8336 (Syntax 4)..."
UCM_CARD_DIR="/usr/share/alsa/ucm2/Intel/sof-essx8336"
UCM_CONFD_DIR="/usr/share/alsa/ucm2/conf.d/sof-essx8336"
mkdir -p "$UCM_CARD_DIR" "$UCM_CONFD_DIR"

cat > "${UCM_CARD_DIR}/sof-essx8336.conf" <<'EOF'
Syntax 4

BootSequence [
	cset "name='Left Headphone Mixer Left DAC Switch' on"
	cset "name='Right Headphone Mixer Right DAC Switch' on"
	cset "name='Digital Mic Mux' 0"
	cset "name='Headphone Playback Volume' 100%"
	cset "name='Headphone Mixer Volume' 100%"
	cset "name='DAC Playback Volume' 80%"
	cset "name='DAC Source Mux' 0"
	cset "name='ALC Capture Switch' off"
	cset "name='ADC Capture Volume' 60%"
]

Define.DeviceDmic ""

If.devdmic {
	Condition {
		Type String
		Haystack "${CardComponents}"
		Needle "cfg-dmics:"
	}
	True.Define.DeviceDmic "Dmic"
}

SectionUseCase."HiFi" {
	File "/Intel/sof-essx8336/HiFi.conf"
	Comment "Play and record HiFi quality Music"
}

If.dmic {
	Condition {
		Type String
		Empty "${var:DeviceDmic}"
	}
	False.If.Dmic0 {
		Condition {
			Type ControlExists
			Control "name='Dmic0 Capture Volume'"
		}
		True.BootSequence [
			cset "name='Dmic0 Capture Volume' 70%"
		]
	}
}
EOF

cat > "${UCM_CARD_DIR}/HiFi.conf" <<'EOF'
SectionVerb {
	EnableSequence [
		disdevall ""
		cset "name='Headphone Switch' off"
		cset "name='Headset Mic Switch' off"
		cset "name='Internal Mic Switch' off"
		cset "name='DAC Mono Mix Switch' off"
	]
}

If.amic {
	Condition {
		Type String
		Empty "${var:DeviceDmic}"
	}
	True.SectionDevice."Mic" {
		Comment "Analog Microphone"

		ConflictingDevice [
			"Headset"
		]

		EnableSequence [
			cset "name='Differential Mux' lin1-rin1"
			cset "name='Internal Mic Switch' on"
		]

		DisableSequence [
			cset "name='Internal Mic Switch' off"
		]

		Value {
			CapturePriority 100
			CapturePCM "hw:${CardId}"
			CaptureMixerElem "ADC PGA Gain"
			CaptureMasterElem "ADC"
		}
	}
}

If.dmic {
	Condition {
		Type String
		Empty "${var:DeviceDmic}"
	}
	False.SectionDevice."${var:DeviceDmic}" {
		Comment "Digital Microphone"

		Value {
			CapturePriority 100
			CapturePCM "hw:${CardId},1"
			CaptureMixerElem "Dmic0"
			CaptureVolume "Dmic0 Capture Volume"
			CaptureSwitch "Dmic0 Capture Switch"
		}
	}
}

SectionDevice."Speaker" {
	Comment "Speakers"

	ConflictingDevice [
		"Headphones"
	]

	EnableSequence [
		cset "name='Speaker Switch' on"
	]

	DisableSequence [
		cset "name='Speaker Switch' off"
	]

	Value {
		PlaybackPriority 100
		PlaybackPCM "hw:${CardId}"
		PlaybackMixerElem "Headphone Mixer"
		PlaybackMasterElem "DAC"
	}
}

SectionDevice."Headphones" {
	Comment "Headphones"

	ConflictingDevice [
		"Speaker"
	]

	Value {
		PlaybackPriority 300
		PlaybackPCM "hw:${CardId}"
		PlaybackMixerElem "Headphone Mixer"
		PlaybackMasterElem "DAC"
		JackControl "Headphone Jack"
		JackHWMute "Speaker"
	}
}

SectionDevice."Headset" {
	Comment "Headset Microphone"

	If.conflict {
		Condition {
			Type String
			Empty "${var:DeviceDmic}"
		}
		True.ConflictingDevice [
			"Mic"
		]
	}

	EnableSequence [
		cset "name='Headset Switch' on"
		cset "name='Digital Mic Mux' 'dmic disable'"
	]

	DisableSequence [
		cset "name='Headset Switch' off"
	]

	Value {
		CapturePriority 300
		CapturePCM "hw:${CardId}"
		CaptureMixerElem "ADC PGA Gain"
		CaptureMasterElem "ADC"
		JackControl "Headset Mic Jack"
	}
}

Include.hdmi.File "/Intel/sof-essx8336/Hdmi.conf"
EOF

cat > "${UCM_CARD_DIR}/Hdmi.conf" <<'EOF'
# Use case Configuration for sof-essx8336 (Syntax 4 for Ubuntu 22.04)

If.hdmi1 {
	Condition { Type String Empty "" }
	True {
		Define {
			HdmiNum 1
			HdmiPCM 5
			HdmiCtlIndex 0
			HdmiPrio 500
		}
		Include.hdmi1.File "/codecs/hda/hdmi.conf"
	}
}

If.hdmi2 {
	Condition { Type String Empty "" }
	True {
		Define {
			HdmiNum 2
			HdmiPCM 6
			HdmiCtlIndex 1
			HdmiPrio 600
		}
		Include.hdmi2.File "/codecs/hda/hdmi.conf"
	}
}

If.hdmi3 {
	Condition { Type String Empty "" }
	True {
		Define {
			HdmiNum 3
			HdmiPCM 7
			HdmiCtlIndex 2
			HdmiPrio 700
		}
		Include.hdmi3.File "/codecs/hda/hdmi.conf"
	}
}
EOF

ln -sf "../../Intel/sof-essx8336/sof-essx8336.conf" "${UCM_CONFD_DIR}/sof-essx8336.conf"
echo "[OK]  Profil UCM2 sof-essx8336 (Syntax 4) terpasang."

# --- 4. Reload driver SOF & restart PulseAudio secara langsung ---
echo "[4/4] Memuat ulang driver SOF audio & PulseAudio..."
RELOAD_OK=0
if modprobe -r snd_soc_sof_es8336 2>/dev/null; then :; fi
if modprobe -r snd_sof_pci_intel_apl 2>/dev/null; then
  sleep 1
  modprobe snd_sof_pci_intel_apl
  sleep 2
  RELOAD_OK=1
fi

if [[ -n "$TARGET_USER" ]]; then
  TARGET_UID="$(id -u "$TARGET_USER")"
  sudo -u "$TARGET_USER" XDG_RUNTIME_DIR="/run/user/${TARGET_UID}" systemctl --user restart pulseaudio.service 2>/dev/null || true
fi

echo ""
echo "=== Status Soundcard Saat Ini ==="
cat /proc/asound/cards || true
echo ""

if grep -qiE "sof|es83|essx" /proc/asound/cards 2>/dev/null; then
  echo "[SUKSES] Soundcard SOF ES8336 sudah terdeteksi!"
  # Buka mute mixer utama bila tersedia
  CARD_IDX="$(awk '/sof|es83|essx/ {print $1; exit}' /proc/asound/cards)"
  if [[ -n "$CARD_IDX" ]]; then
    amixer -c "$CARD_IDX" sset 'Left Headphone Mixer Left DAC' on >/dev/null 2>&1 || true
    amixer -c "$CARD_IDX" sset 'Right Headphone Mixer Right DAC' on >/dev/null 2>&1 || true
    amixer -c "$CARD_IDX" sset 'Speaker' on >/dev/null 2>&1 || true
    amixer -c "$CARD_IDX" sset 'Headphone' 100% unmute >/dev/null 2>&1 || true
    amixer -c "$CARD_IDX" sset 'Headphone Mixer' 100% unmute >/dev/null 2>&1 || true
    amixer -c "$CARD_IDX" sset 'DAC' 80% unmute >/dev/null 2>&1 || true
  fi
  echo "Uji suara sekarang dengan perintah:"
  echo "  speaker-test -c 2 -t wav -l 1"
  echo ""
  echo "Catatan: Jika soundcard sudah muncul tapi speaker internal masih senyap (hanya headphone bunyi),"
  echo "         coba jalankan dengan opsi quirk lalu reboot:"
  echo "           sudo ./scripts/fix_audio_es8336.sh --quirk 0x42"
  echo "           (atau nilai alternatif: 0x02, 0x22, 0x82)"
else
  if [[ "$RELOAD_OK" -eq 0 ]]; then
    echo "[INFO] Modul kernel sedang sibuk. Silakan REBOOT laptop Anda agar firmware baru aktif:"
    echo "         sudo reboot"
  else
    echo "[WARN] Soundcard belum muncul setelah reload langsung. Silakan REBOOT lalu cek 'aplay -l' & 'dmesg | grep -i sof'."
  fi
fi
