#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AvianAutoStudio — One-Click Push ke GitHub
# Remote : https://github.com/Zozodoank/Burung.git
# ============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REMOTE_URL="${GITHUB_REMOTE_URL:-https://github.com/Zozodoank/Burung.git}"
BRANCH_NAME="${GITHUB_BRANCH:-main}"
PAUSE_ON_EXIT=0
AUTO_COMMIT=0
COMMIT_MSG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pause)
      PAUSE_ON_EXIT=1
      shift
      ;;
    --auto|-y)
      AUTO_COMMIT=1
      shift
      ;;
    -m|--message)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --message membutuhkan teks pesan commit." >&2
        exit 1
      fi
      COMMIT_MSG="$2"
      AUTO_COMMIT=1
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Pemakaian: ./push_github.sh [OPSI] [pesan commit]

Opsi:
  -m, --message <pesan>   Langsung commit & push dengan pesan tertentu
  -y, --auto              Commit otomatis tanpa tanya pesan commit
  --pause                 Tahan jendela terminal sebelum ditutup (mode klik GUI)
  -h, --help              Tampilkan bantuan ini
EOF
      exit 0
      ;;
    *)
      if [[ -z "$COMMIT_MSG" ]]; then
        COMMIT_MSG="$1"
        AUTO_COMMIT=1
      else
        COMMIT_MSG="${COMMIT_MSG} $1"
      fi
      shift
      ;;
  esac
done

pause_if_needed() {
  if [[ "$PAUSE_ON_EXIT" -eq 1 && -t 0 ]]; then
    echo ""
    read -r -p "Tekan ENTER untuk menutup jendela..." _ || true
  fi
}

on_exit() {
  local code=$?
  if [[ "$code" -ne 0 ]]; then
    echo ""
    echo "[GAGAL] Push ke GitHub belum berhasil (exit code: ${code})."
    echo "        Tips: GitHub HTTPS memerlukan Personal Access Token (PAT), bukan password akun."
    echo "        Buat token di: https://github.com/settings/tokens (centang scope 'repo')."
  fi
  pause_if_needed
}
trap on_exit EXIT

echo "============================================================================"
echo "  AVIAN AUTO STUDIO // ONE-CLICK PUSH KE GITHUB"
echo "  Repo   : ${REMOTE_URL}"
echo "  Branch : ${BRANCH_NAME}"
echo "  Folder : ${SCRIPT_DIR}"
echo "============================================================================"
echo ""

if ! command -v git >/dev/null 2>&1; then
  echo "[ERROR] git belum terpasang. Pasang dulu dengan: sudo apt update && sudo apt install -y git" >&2
  exit 1
fi

# 1. Inisialisasi repo git jika belum ada, dan pastikan tidak sedang tertahan di tengah rebase/merge
if [[ -d "$SCRIPT_DIR/.git/rebase-merge" || -d "$SCRIPT_DIR/.git/rebase-apply" ]]; then
  echo "[WARN] Terdeteksi rebase yang belum selesai sebelumnya — membatalkan rebase lama agar repo bersih..."
  git rebase --abort || true
fi

if [[ ! -d "$SCRIPT_DIR/.git" ]]; then
  echo "[1/5] Menginisialisasi repository Git baru (branch '${BRANCH_NAME}')..."
  git init -b "$BRANCH_NAME"
else
  CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")"
  if [[ -n "$CURRENT_BRANCH" && "$CURRENT_BRANCH" != "HEAD" && "$CURRENT_BRANCH" != "$BRANCH_NAME" ]]; then
    echo "[INFO] Branch aktif saat ini '${CURRENT_BRANCH}', memastikan branch '${BRANCH_NAME}'..."
    git branch -M "$BRANCH_NAME"
  fi
fi

# 2. Pastikan identitas Git (user.name & user.email) sudah terisi
GIT_NAME="$(git config user.name 2>/dev/null || true)"
GIT_EMAIL="$(git config user.email 2>/dev/null || true)"

if [[ -z "$GIT_NAME" ]]; then
  if [[ "$AUTO_COMMIT" -eq 0 && -t 0 ]]; then
    read -r -p "Masukkan Git user.name [Zozodoank]: " INPUT_NAME || true
    GIT_NAME="${INPUT_NAME:-Zozodoank}"
  else
    GIT_NAME="Zozodoank"
  fi
  git config user.name "$GIT_NAME"
  echo "[INFO] Set git user.name = ${GIT_NAME}"
fi

if [[ -z "$GIT_EMAIL" ]]; then
  DEFAULT_EMAIL="${GIT_NAME}@users.noreply.github.com"
  if [[ "$AUTO_COMMIT" -eq 0 && -t 0 ]]; then
    read -r -p "Masukkan Git user.email [${DEFAULT_EMAIL}]: " INPUT_EMAIL || true
    GIT_EMAIL="${INPUT_EMAIL:-$DEFAULT_EMAIL}"
  else
    GIT_EMAIL="$DEFAULT_EMAIL"
  fi
  git config user.email "$GIT_EMAIL"
  echo "[INFO] Set git user.email = ${GIT_EMAIL}"
fi

# Simpan kredensial HTTPS secara lokal agar tidak perlu mengetik PAT berulang kali
if [[ -z "$(git config credential.helper 2>/dev/null || true)" ]]; then
  git config credential.helper store
  echo "[INFO] Credential helper diaktifkan (token GitHub akan disimpan otomatis setelah login pertama)."
fi

# 3. Pastikan remote origin mengarah ke https://github.com/Zozodoank/Burung.git
echo "[2/5] Memeriksa remote origin..."
EXISTING_ORIGIN="$(git remote get-url origin 2>/dev/null || true)"
if [[ -z "$EXISTING_ORIGIN" ]]; then
  git remote add origin "$REMOTE_URL"
  echo "[OK]   Remote origin ditambahkan: ${REMOTE_URL}"
elif [[ "$EXISTING_ORIGIN" != "$REMOTE_URL" ]]; then
  git remote set-url origin "$REMOTE_URL"
  echo "[OK]   Remote origin diperbarui ke: ${REMOTE_URL}"
else
  echo "[OK]   Remote origin sudah sesuai."
fi

# 4. Pastikan .env dan cookies.txt TIDAK pernah ikut ter-commit
echo "[3/5] Menyiapkan perubahan & mengecek keamanan .env dan cookies..."
git add -A

# Perlindungan ekstra: pastikan .env & cookies.txt tidak pernah masuk staging / index
for secret_file in .env cookies.txt; do
  if git ls-files --error-unmatch "$secret_file" >/dev/null 2>&1; then
    git rm --cached -q "$secret_file" || true
  fi
  git reset -q HEAD -- "$secret_file" 2>/dev/null || true
done

if git diff --cached --name-only | grep -qE '^(\.env|.*cookies.*\.txt)$'; then
  echo "[ERROR] File sensitif (.env / cookies) terdeteksi di staging! Push dibatalkan demi keamanan Anda." >&2
  exit 1
fi

STAGED_COUNT="$(git diff --cached --name-only | wc -l | tr -d ' ')"
if [[ "$STAGED_COUNT" -gt 0 ]]; then
  echo "[INFO] ${STAGED_COUNT} file siap di-commit:"
  git status -s | head -n 30
  if [[ "$STAGED_COUNT" -gt 30 ]]; then
    echo "       ... dan $((STAGED_COUNT - 30)) file lainnya."
  fi
  echo ""

  DEFAULT_MSG="Update AvianAutoStudio ($(date '+%Y-%m-%d %H:%M'))"
  if [[ -z "$COMMIT_MSG" ]]; then
    if [[ "$AUTO_COMMIT" -eq 0 && -t 0 ]]; then
      read -r -p "Pesan commit [ENTER = '${DEFAULT_MSG}']: " USER_MSG || true
      COMMIT_MSG="${USER_MSG:-$DEFAULT_MSG}"
    else
      COMMIT_MSG="$DEFAULT_MSG"
    fi
  fi

  echo "[4/5] Membuat commit: \"${COMMIT_MSG}\"..."
  git commit -m "$COMMIT_MSG"
else
  echo "[4/5] Tidak ada perubahan baru untuk di-commit (working tree bersih)."
  if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    echo "[ERROR] Belum ada commit sama sekali di repository ini." >&2
    exit 1
  fi
fi

# 5. Sinkronisasi jika remote sudah berisi commit awal, lalu push ke GitHub
echo ""
echo "[5/5] Mengirim (push) ke ${REMOTE_URL} (branch ${BRANCH_NAME})..."
echo "      Jika diminta login:"
echo "      - Username : Zozodoank"
echo "      - Password : isi dengan GitHub Personal Access Token (PAT)"
echo ""

if git push -u origin "$BRANCH_NAME"; then
  echo ""
  echo "============================================================================"
  echo "  [SUKSES] Semua perubahan berhasil di-push ke:"
  echo "           ${REMOTE_URL} (branch ${BRANCH_NAME})"
  echo "============================================================================"
else
  echo ""
  echo "[INFO] Push langsung ditolak (ada commit baru di remote GitHub)."
  echo "       Mencoba sinkronisasi (git pull --rebase --autostash) lalu push ulang..."
  if ! git pull --rebase --autostash origin "$BRANCH_NAME"; then
    echo "[WARN] Terjadi konflik saat rebase. Membatalkan rebase agar folder kerja tetap aman..."
    git rebase --abort 2>/dev/null || true
    echo "[ERROR] Silakan selesaikan konflik secara manual atau periksa 'git status'." >&2
    exit 1
  fi
  git push -u origin "$BRANCH_NAME"
  echo ""
  echo "============================================================================"
  echo "  [SUKSES] Sinkronisasi & push berhasil ke:"
  echo "           ${REMOTE_URL} (branch ${BRANCH_NAME})"
  echo "============================================================================"
fi
