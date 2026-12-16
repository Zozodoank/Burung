# AvianAutoStudio (Ubuntu 22.04 – 26.04 Edition)

Autonomous 1440×2560 vertical wildlife mini-documentary studio adapted and hardened for **Ubuntu 22.04 LTS through Ubuntu 26.04 LTS** (Desktop & Headless Server, `x86_64` & `arm64`).

## Why This Adaptation Works Across Ubuntu 22 – 26

| Ubuntu Release | System Python | System FFmpeg | How AvianAutoStudio Stays Stable |
| :--- | :--- | :--- | :--- |
| **22.04 LTS (Jammy)** | 3.10 | 4.4.x | Provisions isolated **Python 3.12** via `uv` so latest `yt-dlp`, `google-genai`, `onnxruntime`, `av`, and `kokoro-onnx` install cleanly via binary wheels without touching system Python. |
| **24.04 LTS (Noble)** | 3.12 | 6.1.x | Fully isolated `.venv` (zero PEP 668 `EXTERNALLY-MANAGED` errors); static font + `fc-match` discovery avoids variable-font weight issues. |
| **24.10 / 25.04 / 25.10** | 3.12 – 3.13 | 7.x | Compatible `libass` / `amix` / VA-API / NVENC pipelines tested across FFmpeg 4.4 – 8.x. |
| **26.04 LTS (Resolute)** | 3.14 | 7.x – 8.x | Avoids Ubuntu 26.04's Python 3.14 wheel gap (`kokoro-onnx < 3.14`) by pinning `.venv` to **Python 3.12** automatically via `uv`. |

## Key Ubuntu Features

- **Linux Hardware Encoding Auto-Probe**: Automatically tests `h264_nvenc` (NVIDIA) → `h264_vaapi` (Intel & AMD via `/dev/dri/renderD128`) → `h264_qsv` (Intel QSV) → `libx264` (CPU) at the **actual 1440×2560 target resolution**, with automatic runtime fallback to `libx264` if a GPU driver fails mid-batch.
- **POSIX Process-Group Isolation**: Every `ffmpeg`, `yt-dlp`, and `deno` subprocess runs in its own session/PGID (`start_new_session=True`), so **FORCE STOP** terminates the entire child process tree cleanly with zero orphan processes.
- **Ubuntu Font Discovery**: Resolves crisp system fonts (`Liberation Sans`, `DejaVu Sans`, `Ubuntu`, `Noto Sans`, or `Montserrat`) via static Ubuntu paths and `fontconfig` (`fc-list` / `fc-match`) for both Pillow thumbnails/contact sheets and FFmpeg `libass` `.ass` subtitles.
- **Whisper CUDA Auto-Recovery**: Detects lazy `libcudnn` / `libcublas` runtime errors during transcription and falls back smoothly to `cpu/int8` instead of crashing the batch.
- **Desktop & Headless Server Ready**: Auto-discovers LAN IPv4 URLs via `iproute2` for Android browser control, skips browser launch automatically over SSH/headless sessions, and includes a `systemd --user` service installer.

## Quick Start

### 1. Install Prerequisites & Python Environment
```bash
chmod +x install_ubuntu.sh start_studio.sh run_tests.sh scripts/install_systemd_service.sh
./install_ubuntu.sh
```

> **No-sudo / User-space mode**: If you want to set up `.venv` + Python 3.12 + Deno first without `sudo`, run `./install_ubuntu.sh --user-only` and install FFmpeg separately with:
> ```bash
> sudo apt update && sudo apt install -y ffmpeg libsndfile1 espeak-ng libespeak-ng1 libgomp1 fontconfig fonts-dejavu-core fonts-liberation2
> ```

### 2. Configure `.env`
Edit `.env` and add your Gemini API key:
```bash
nano .env
```
Set `GEMINI_API_KEY=...` (and optionally `YTDLP_COOKIES_BROWSER=firefox` or `YTDLP_COOKIES_FILE=...` if YouTube triggers anti-bot checks).

### 3. Start the Studio
```bash
./start_studio.sh
```
- Local URL: `http://127.0.0.1:8765`
- Android LAN URL: printed in terminal (if UFW is enabled, allow port 8765: `sudo ufw allow 8765/tcp`)
- Headless / SSH mode: `./start_studio.sh --no-browser`

### 4. Run Verification & Tests
```bash
./run_tests.sh
```

### 5. Optional: Run 24/7 as a `systemd` User Service
```bash
./scripts/install_systemd_service.sh
# Keep running after logout / reboot:
sudo loginctl enable-linger "$USER"
```
