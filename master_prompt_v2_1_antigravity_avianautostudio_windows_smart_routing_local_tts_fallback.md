# MASTER ARCHITECTURAL PROMPT v2.1: AVIAN AUTO STUDIO (WINDOWS EDITION — SMART ROUTING & FREE-TIER OPTIMIZED)

Bertindaklah sebagai **Principal Full-Stack AI Systems Architect & Multimedia Automation Engineer**. Bangun aplikasi otomasi lokal produksi penuh untuk **Windows 10/11** bernama **AvianAutoStudio**—sebuah pabrik otonom penghasil video YouTube Shorts vertikal (**9:16**, resolusi **`1440x2560` QHD**, 30 fps) bertema dokumenter kehidupan, perilaku, dan karakter burung serta unggas liar dalam **bahasa Inggris** dengan narasi *storytelling* lambat dan hangat.

Aplikasi ini dioptimalkan secara ekstrem untuk **Gemini API Free Tier (Seri Gemini 3 ke atas)** menggunakan **Smart Routing 3-Pool** (hemat kuota harian hingga 40–160+ video/hari), arsitektur **1-Call Gemini TTS** dengan opsi **Auto-Fallback ke Kokoro-82M / Edge-TTS lokal Windows**, serta antarmuka web **High-Contrast Neon Control Center** lengkap dengan tombol `START BATCH`, `STOP AFTER CURRENT`, `FORCE STOP`, pemantauan kuota *real-time*, pratinjau grid evaluasi 9:16, dan **Auto-Stop** saat seluruh pool Gemini aktif kehabisan kuota.

---

## 1. ARSITEKTUR PROYEK & STRUKTUR DIREKTORI

Buat seluruh struktur file berikut di direktori root proyek. Wajib gunakan `pathlib.Path` secara konsisten di seluruh kode Python agar 100% aman terhadap path Windows yang mengandung spasi.

    AvianAutoStudio/
    ├── start_studio.bat                # One-click launcher Windows (cek Python/FFmpeg, venv, install deps, launch server + browser)
    ├── requirements.txt                # fastapi, uvicorn[standard], websockets, google-genai, yt-dlp, pillow, imagehash, faster-whisper, edge-tts, kokoro-onnx, soundfile, numpy, pydantic, aiofiles, python-dotenv
    ├── .env.example                    # GEMINI_API_KEY, YTDLP_COOKIES_FILE, YTDLP_COOKIES_BROWSER, WHISPER_MODEL=small.en, TTS_FALLBACK_MODE=auto_local
    ├── config/
    │   └── settings.json               # Konfigurasi Smart Routing 3-Pool, RPM pacing, threshold bersih (>=50%), target durasi (75-85s), TTS fallback config, encoder preference
    ├── data/
    │   ├── studio.db                   # Database SQLite (WAL mode) - dibuat otomatis saat inisialisasi
    │   └── seed_species.py             # Seeder awal 150+ spesies burung & unggas lintas kategori + utilitas ekspansi ke 1.000+ spesies
    ├── assets/
    │   ├── models/                     # Folder cache otomatis model lokal Kokoro-82M ONNX (kokoro-v1.0.onnx & voices-v1.0.bin)
    │   ├── ambience/                   # Stok audio latar alam lokal royalty-free (hutan, angin, kicauan tipis) + auto-generator fallback jika kosong
    │   └── music/                      # Stok musik dokumenter sinematik pelan (opsional)
    ├── output/                         # Folder hasil per video: {YYYYMMDD}_{slug}/ ({slug}_1440p.mp4, metadata.json, cover.jpg)
    ├── temp/                           # Workspace sementara terisolasi per job (dibersihkan via safe_cleanup())
    └── app/
        ├── __init__.py
        ├── main.py                     # FastAPI server, WebSocket /ws/live, static preview serving, REST endpoints kontrol & toggle TTS mode
        ├── db.py                       # SQLite manager (WAL mode), schema migration, crash recovery, atomic queue operations
        ├── quota_guard.py              # Smart Routing 3-Pool QuotaGuard (vision, script, tts) dengan 3-status (ACTIVE/COOLDOWN/EXHAUSTED), RPM pacing, & Global Auto-Stop
        ├── species_manager.py          # Round-robin category rotation & Gemini batch species pool expander
        ├── youtube_scout.py            # Anti-bot yt-dlp metadata scout, low-res stream frame sampler, perceptual hash dedup, partial HD download
        ├── vision_judge.py             # Contact-sheet 9:16 builder + Vision Pool evaluator (gemini-3.5-flash-lite) + complementary candidate accumulator
        ├── script_tts_engine.py        # 6-segment slow documentary scriptwriter (Script Pool) + 1-Call Gemini TTS + Auto-Fallback Kokoro-82M / Edge-TTS
        ├── subtitle_engine.py          # Local faster-whisper word-level transcription, 6-segment timestamp aligner (Audio-First Sync), & clean .ass subtitle generator
        ├── video_renderer.py           # Auto-detect GPU encoder (NVENC/AMF/QSV/x264), audio-first visual sync, audio ducking, 1440p render, cover extractor
        ├── worker.py                   # Background orchestrator dengan graceful stop & force stop subprocess termination
        └── static/
            └── index.html              # Single-file High-Contrast Neon Dashboard (HTML5 + Tailwind CDN + Vanilla JS + WebSocket)

---

## 2. DATABASE SQLITE & MANAJEMEN ANTREAN (`app/db.py` & `app/species_manager.py`)

Jangan menyimpan status antrean di file JSON biasa yang rentan korup saat PC mati atau proses dihentikan paksa. Gunakan **SQLite (`data/studio.db`)** dengan `PRAGMA journal_mode=WAL;` dan `PRAGMA busy_timeout=5000;`.

### Skema Tabel Wajib
1. **`species`**:
   * `id` (INTEGER PRIMARY KEY), `common_name` (TEXT UNIQUE), `scientific_name` (TEXT UNIQUE), `category` (TEXT: `raptor`, `poultry`, `waterfowl`, `exotic`, `songbird`, `owl`, `wader`, `seabird`, `parrot`, `flightless`), `status` (TEXT: `pending`, `processing`, `completed`, `skipped_low_footage`, `failed`), `attempts` (INTEGER DEFAULT 0), `last_attempt_at` (TEXT), `output_dir` (TEXT), `error_note` (TEXT).
2. **`processed_videos`**:
   * `video_id` (TEXT PRIMARY KEY), `species_id` (INTEGER), `title` (TEXT), `clean_ratio` (REAL), `usable_seconds` (REAL), `verdict` (TEXT: `approved`, `partial_used`, `rejected`, `duplicate`), `created_at` (TEXT).
3. **`render_history`**:
   * `id` (INTEGER PRIMARY KEY), `species_id` (INTEGER), `mp4_path` (TEXT), `metadata_path` (TEXT), `cover_path` (TEXT), `duration_sec` (REAL), `clean_score_avg` (REAL), `candidates_used` (INTEGER), `vision_model_used` (TEXT), `script_model_used` (TEXT), `tts_engine_used` (TEXT), `encoder_used` (TEXT), `created_at` (TEXT).
4. **`system_logs`**:
   * `id` (INTEGER PRIMARY KEY), `level` (TEXT), `module` (TEXT), `message` (TEXT), `created_at` (TEXT).

### Aturan Rotasi & Crash Recovery
* **Startup Crash Recovery:** Setiap kali server dimulai, ubah seluruh baris di tabel `species` yang masih berstatus `processing` kembali menjadi `pending` dan bersihkan folder yatim di `temp/`.
* **Round-Robin Category Rotation:** Fungsi `pick_next_species()` wajib memilih spesies `pending` dari **kategori yang berbeda** dari spesies yang terakhir diproses agar konten harian selalu bervariasi (`raptor` -> `poultry` -> `exotic` -> `waterfowl`).
* **Seeder & Expander:** `data/seed_species.py` otomatis mengisi minimal **150 spesies burung & unggas liar autentik** saat database kosong (mencakup *Greater Bird-of-Paradise, Secretarybird, Shoebill Stork, Green Junglefowl, Harpy Eagle, Great Hornbill, Resplendent Quetzal, Cassowary, Victoria Crowned Pigeon, Superb Lyrebird, Lilac-breasted Roller, Bowerbird*, dll.). Sediakan pula endpoint `/api/species/expand` yang memakai pool `vision` (`gemini-3.5-flash-lite`) untuk menambah +200 spesies baru secara `INSERT OR IGNORE` ke SQLite hingga ribuan spesies.

---

## 3. SMART ROUTING 3-POOL QUOTAGUARD & AUTO-STOP (`app/quota_guard.py`)

Daftar nama model **wajib dibaca dari `config/settings.json`** (tidak di-hardcode di logika Python) agar mudah diperbarui kapan saja:

    {
      "model_pools": {
        "vision": [
          {"id": "gemini-3.5-flash-lite", "rpm_limit": 15, "min_interval_sec": 4.5},
          {"id": "gemini-3.1-flash-lite", "rpm_limit": 15, "min_interval_sec": 4.5}
        ],
        "script": [
          {"id": "gemini-3.8-flash", "rpm_limit": 5, "min_interval_sec": 13.0},
          {"id": "gemini-3.6-flash", "rpm_limit": 5, "min_interval_sec": 13.0},
          {"id": "gemini-3.5-flash-lite", "rpm_limit": 15, "min_interval_sec": 4.5},
          {"id": "gemini-3.1-flash-lite", "rpm_limit": 15, "min_interval_sec": 4.5}
        ],
        "tts": [
          {"id": "gemini-3.8-flash-tts", "rpm_limit": 3, "min_interval_sec": 21.0}
        ]
      },
      "tts_config": {
        "fallback_mode": "auto_local",
        "local_priority": ["kokoro", "edge_tts"],
        "kokoro_voice": "bm_george",
        "kokoro_speed": 0.86,
        "edge_voice": "en-GB-RyanNeural",
        "edge_rate": "-12%",
        "edge_pitch": "-2Hz"
      },
      "cooldown_seconds": 65,
      "min_clean_percent": 50,
      "min_continuous_clip_sec": 3.5,
      "target_clean_duration_sec": 75,
      "max_candidates_per_species": 4,
      "target_resolution": [1440, 2560],
      "fps": 30
    }

### Aturan Smart Routing & Shared State
* **Vision Pool (`vision`):** Khusus menyaring contact sheet 9:16 (pekerjaan berulang 1–4x per spesies). Memprioritaskan `gemini-3.5-flash-lite` (~500 RPD) sehingga tidak membakar kuota tipis Flash utama.
* **Script Pool (`script`):** Menulis naskah dokumenter 6 segmen (hanya 1x per spesies). Memprioritaskan kualitas narasi tertinggi (`gemini-3.8-flash` -> `gemini-3.6-flash`), lalu otomatis **fallback ke `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite`** begitu jatah ~20 RPD masing-masing model Flash utama habis.
* **Shared Model State:** Jika model yang sama muncul di dua pool (misalnya `gemini-3.5-flash-lite`), status `ACTIVE`/`COOLDOWN`/`EXHAUSTED` dan timer RPM-nya **dibagi bersama** secara konsisten oleh `QuotaGuard`.
* **Proactive RPM Pacing:** Sebelum mengirim request ke suatu model, `QuotaGuard` memeriksa waktu panggilan terakhir model tersebut. Jika belum melewati `min_interval_sec` (misalnya `13.0 detik` untuk `gemini-3.8-flash` yang berbatas 5 RPM), sistem melakukan *sleep* ringan terlebih dahulu untuk mencegah `429` yang tidak perlu.

### Aturan 3 Status Model & Pemicu Auto-Stop
Setiap model dilacak dengan tepat **3 status**:
1. **`ACTIVE`**: Siap digunakan.
2. **`COOLDOWN`**: Dipicu saat terjadi error `429 RESOURCE_EXHAUSTED` (limit RPM/per menit) atau `503`. Model dikunci selama `65 detik` (tampilkan hitung mundur di dashboard), lalu permintaan langsung dialihkan ke model `ACTIVE` berikutnya di pool yang sama.
3. **`EXHAUSTED`**: Dipicu hanya jika:
   * Pesan error API secara eksplisit menyebut batas harian (*daily quota* / *per day* / `RPD`), **ATAU**
   * Model kembali menerima `429` segera setelah masa `COOLDOWN` berakhir dan dicoba ulang.

### Logika Auto-Stop Global (Sadar Mode TTS)
* **Wajib Auto-Stop** jika **100% model di pool `vision` berstatus `EXHAUSTED`** **ATAU** **100% model di pool `script` berstatus `EXHAUSTED`**.
* **Perlakuan Khusus Pool `tts`:**
  * Jika `tts_config.fallback_mode == "auto_local"` (DEFAULT): Saat seluruh model Gemini di pool `tts` berstatus `EXHAUSTED`, sistem **TIDAK BERHENTI**—melainkan otomatis beralih ke mesin TTS lokal Windows (**Kokoro-82M ONNX** -> fallback **Edge-TTS**) dan menampilkan badge `LOCAL TTS FALLBACK ACTIVE` di dashboard. Produksi terus berjalan hingga pool `vision` atau `script` benar-benar habis.
  * Jika `tts_config.fallback_mode == "strict_gemini"`: Saat seluruh model di pool `tts` berstatus `EXHAUSTED`, sistem langsung memicu **Global Auto-Stop** (`AUTO-STOPPED: GEMINI TTS QUOTA EXHAUSTED`).
* Jika semua model di pool wajib sedang `COOLDOWN` (belum `EXHAUSTED`), worker menunggu sisa waktu cooldown tercepat selesai sambil menampilkan hitung mundur di dashboard.

---

## 4. ANTI-BOT YOUTUBE SCOUT & PARTIAL DOWNLOAD (`app/youtube_scout.py`)

**DILARANG mengunduh video 1080p/4K utuh sebelum lolos evaluasi Gemini Vision.** Terapkan alur hemat bandwidth 2 tahap:

### Tahap 1: Pencarian Metadata & Low-Res Stream Frame Sampling
1. **Anti-Bot Protection:**
   * Jeda acak (*jitter*) `5 hingga 12 detik` antar-pencarian `yt-dlp`.
   * Dukung `.env` opsional: `YTDLP_COOKIES_FILE` (`--cookies`) atau `YTDLP_COOKIES_BROWSER` (`--cookies-from-browser chrome|edge`).
2. **Multi-Query Rotation per Spesies:**
   * Query 1: `"{common_name} wildlife documentary 4k"`
   * Query 2: `"{common_name} wild behavior nature"`
   * Query 3: `"{scientific_name} in the wild"`
   * Jalankan `--flat-playlist --dump-json` (`ytsearch10:...`) untuk menyaring metadata tanpa mengunduh video.
3. **Filter Metadata Keras:**
   * Lewati `video_id` yang sudah tercatat di tabel SQLite `processed_videos`.
   * Tolak durasi `< 50 detik` atau `> 900 detik` (15 menit).
   * Tolak judul dengan kata terlarang (case-insensitive): `compilation`, `meme`, `funny`, `cartoon`, `animation`, `ai generated`, `minecraft`, `game`, `hunting`, `cooking`, `recipe`, `mukbang`, `pet shop`, `in cage`, `for sale`, `#shorts`.
   * Verifikasi ketersediaan stream minimal tinggi `1080p` (prioritas `1440p` / `2160p`).
4. **Low-Res Stream Sampling (Tanpa Download Utuh):**
   * Ambil direct stream URL resolusi rendah (`bestvideo[height<=480]`) via `yt-dlp -g`.
   * Ekstrak **16 frame sampel** merata (5%–95% durasi) langsung via FFmpeg dari stream URL tersebut (fallback unduh cepat `360p` sementara hanya jika stream menolak *seeking*, lalu segera hapus).
   * Lakukan **center-crop 9:16** (`crop_w = int(h * 9 / 16)`) tepat di tengah tiap frame, beri stempel waktu (`[00:14]`, `[00:28]`, dst.), dan susun jadi contact sheet grid `4x4` (`temp/{job_id}/grid_{video_id}.jpg`).
5. **Perceptual Hash Deduplication (`imagehash`):**
   * Hitung `imagehash.phash()` pada sampel kandidat. Jika mayoritas hash memiliki jarak Hamming `<= 8` terhadap kandidat lain pada spesies yang sama, langsung tolak sebagai duplikat/*re-upload* sebelum memanggil Gemini Vision.

### Tahap 2: Partial HD Download (`--download-sections`)
* Setelah `vision_judge.py` mengembalikan daftar timestamp bersih (`usable_clips`), unduh **HANYA segmen timestamp terpilih** (margin aman `-1.5 detik` awal dan `+1.5 detik` akhir) dalam kualitas terbaik (`bestvideo[height>=1080][height<=2160][ext=mp4]/bestvideo[height>=1080]`, **tanpa audio**) memakai `yt-dlp --download-sections "*start-end" --force-keyframes-at-cuts`.

---

## 5. EVALUASI FRAME TENGAH 9:16 & KANDIDAT PELENGKAP (`app/vision_judge.py`)

Kirim contact sheet `4x4` (area tengah 9:16) ke **Vision Pool** (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite`) via `QuotaGuard` dengan `response_mime_type="application/json"`.

### Kriteria Ketat Gemini Vision
Tolak panel pada grid 9:16 yang mengandung:
* Kandang besi, kawat, jaring, tembok bangunan, atau suasana penangkaran buatan.
* Tangan manusia, pawang, wajah manusia, atau kotak blur sensor.
* *Split-screen*, bingkai tambahan, teks/subtitle permanen, atau watermark/logo besar di area tengah 9:16.
* Burung terpotong parah di luar frame tengah 9:16 atau blur gerakan/kompresi berat.

### Output JSON & Akumulasi Kandidat Pelengkap
* JSON wajib berisi `clean_percentage` (0–100), `reject_reasons`, dan `usable_clips` (`start_sec`, `end_sec`, `action_tag`, `visual_quality_score`) dengan syarat:
  * **Durasi kontinu minimum per klip wajib `>= 3.5 detik`** (tolak potongan terputus 1–2 detik).
  * `action_tag` wajib dipetakan ke 1 dari 6 babak: `hook_behavior`, `habitat_life`, `physical_detail`, `social_courtship`, `foraging_ecology`, `closing_shot`.
* **Lolos Langsung:** Jika Kandidat #1 mencapai `clean_percentage >= 50` **DAN** total durasi `usable_clips >= 75 detik`, lanjut langsung ke Partial HD Download & produksi.
* **Akumulasi Pelengkap:** Jika syarat belum tercapai, simpan segmen bersih Kandidat #1 (jika menyumbang minimal `15 detik` klip bersih valid), lalu evaluasi Kandidat #2 hingga maksimal **`MAX_CANDIDATES = 4`** sampai terkumpul total **`>= 75 detik`** dengan rata-rata tertimbang kebersihan **`>= 50%`**. Jika tetap gagal setelah 4 kandidat, tandai `skipped_low_footage` di SQLite, bersihkan `temp/`, dan pindah ke spesies berikutnya.

---

## 6. PIPELINE AUDIO-FIRST: SCRIPT POOL, 1-CALL TTS + LOCAL FALLBACK, & WHISPER ALIGNMENT

**URUTAN EKSEKUSI WAJIB DIKUNCI (Audio-First Sync):** Naskah -> 1x Generate Master Audio -> Whisper Alignment & Subtitle -> Potong & Sinkronkan Video mengikuti durasi eksak setiap segmen audio.

### A. Naskah Dokumenter 6 Babak (`app/script_tts_engine.py`)
* Panggil **Script Pool** (`gemini-3.8-flash` -> `gemini-3.6-flash` -> fallback `gemini-3.5-flash-lite`) via `QuotaGuard` (`response_mime_type="application/json"`).
* Gaya penulisan: *BBC Earth / David Attenborough mini-documentary style* dalam bahasa Inggris—hangat, bercerita, akurat secara biologis, total **145–165 kata** (durasi bicara ~75–85 detik pada tempo 115–125 WPM).
* Output JSON berisi `title`, `description` (2–3 kalimat + 5 hashtag), dan `segments` (tepat 6 objek berurutan: `hook_behavior`, `habitat_life`, `physical_detail`, `social_courtship`, `foraging_ecology`, `closing_shot`, masing-masing 20–32 kata).

### B. 1-Call Gemini TTS + Auto-Fallback Kokoro-82M / Edge-TTS Lokal
Untuk menghemat kuota `gemini-3.8-flash-tts` (~10 RPD) sebesar **6x lipat**, seluruh 6 segmen digabungkan menjadi **1 kali panggilan TTS utuh** (dipisahkan baris kosong ganda agar ada jeda napas alami antar-babak), bukan 6 panggilan terpisah:

1. **Tier 1 — Gemini TTS 1-Call (`gemini-3.8-flash-tts`):**
   * Kirim naskah utuh 6 paragraf dalam **1 request tunggal** dengan *style instruction*: *"Calm, warm, resonant wildlife documentary narrator. Unhurried storytelling pace around 118 words per minute with clear articulation and distinct natural pauses between paragraphs."*
   * Simpan audio hasil ke `narration_raw.wav`.
2. **Tier 2 — Auto-Fallback Lokal #1: Kokoro-82M ONNX (`kokoro-onnx`):**
   * Aktif otomatis apabila `tts_config.fallback_mode == "auto_local"` dan seluruh model di pool `tts` Gemini sedang `EXHAUSTED` (atau gagal setelah retry).
   * Saat pertama kali dipanggil, otomatis mengunduh file model ringan `kokoro-v1.0.onnx` dan `voices-v1.0.bin` ke `assets/models/` jika belum ada.
   * Sintesis tiap segmen dengan suara dokumenter pria Inggris/AS yang tenang (`bm_george` atau `am_michael`, `speed=0.86`) dan sisipkan *silence padding* `0.50 detik` antar-segmen (`0.80 detik` di akhir), lalu gabungkan menjadi `narration_raw.wav` (100% offline, tanpa batas kuota harian).
3. **Tier 3 — Auto-Fallback Lokal #2: Edge-TTS (`edge-tts`):**
   * Aktif otomatis jika Kokoro-82M gagal diinisialisasi atau file model tidak tersedia.
   * Sintesis memakai suara `en-GB-RyanNeural` (atau `en-US-AndrewMultilingualNeural`) dengan `rate="-12%"` dan `pitch="-2Hz"`, dilengkapi *silence padding* `0.50 detik` antar-segmen.
4. **Master Audio Normalization:**
   * Normalisasikan `narration_raw.wav` ke **`-14 LUFS`** via FFmpeg `loudnorm` menjadi `narration_master.wav`, dan catat engine yang dipakai (`gemini-3.8-flash-tts` / `kokoro-82m` / `edge-tts`) ke log & SQLite.

### C. Whisper Segment Aligner & Subtitle Lokal (`app/subtitle_engine.py`)
* Jalankan **`faster-whisper`** lokal (`small.en`, auto-detect `cuda/float16` -> fallback `cpu/int8`) pada `narration_master.wav` dengan `word_timestamps=True`.
* **Segment Boundary Aligner (Wajib untuk Mode 1-Call TTS):**
  * Cocokkan urutan kata hasil transkripsi Whisper terhadap teks asli 6 segmen (memakai pencocokan sekuensial/fuzzy berurutan) untuk memperoleh timestamp `seg_start` dan `seg_end` eksak tiap segmen (serta fallback proporsional berbasis jumlah kata jika ada kata yang terlewat).
  * Hitung durasi eksak setiap segmen (`seg_duration = seg_end - seg_start`) yang akan menjadi acuan mutlak pemotongan klip di `video_renderer.py`.
* **Generator Subtitle `.ass`:**
  * Kelompokkan kata dari Whisper menjadi potongan pendek **3–5 kata per layar** ke dalam `subtitles.ass` (`PlayResX: 1440`, `PlayResY: 2560`, font `Montserrat SemiBold` / `Segoe UI Bold`, ukuran `68`, warna putih `&H00FFFFFF`, `Outline=3`, `Shadow=2`, tanpa kotak background solid, `Alignment=2`, `MarginV=430`).

---

## 7. RENDERER WINDOWS 1440P, AUTO-DETECT GPU, & HAK CIPTA (`app/video_renderer.py`)

### A. Deteksi Otomatis Hardware Encoder Windows
Saat startup, lakukan uji encode dummy 1 detik nyata untuk memilih encoder tercepat yang tersedia:
1. `h264_nvenc` (NVIDIA GPU: `-preset p5 -rc vbr -cq 19 -b:v 0`)
2. `h264_amf` (AMD GPU: `-quality quality -rc cqp -qp_i 19 -qp_p 20`)
3. `h264_qsv` (Intel QuickSync: `-preset medium -global_quality 20`)
4. `libx264` (CPU fallback: `-preset medium -crf 19 -threads 0`)

### B. Sinkronisasi Visual Audio-First & Audio Ducking
* **Potongan Dinamis Mengikuti Audio:** Untuk setiap segmen (1–6), ambil klip visual yang cocok dengan `action_tag`-nya dan pecah menjadi shot berdurasi **3.8–5.5 detik per shot** (maksimal 6 detik per shot) hingga total durasinya **tepat sama** dengan durasi segmen dari Whisper Aligner.
* **100% Bebas Audio Asli YouTube:** Semua klip sumber wajib diproses dengan flag `-an`.
* **Standarisasi `1440x2560`:** Center-crop `9:16` (`crop=ih*9/16:ih`), *Lanczos scaling* ke `1440:2560`, `fps=30`, `yuv420p`, plus *subtle uniform color grade* (`eq=contrast=1.04:saturation=1.07:gamma=1.01`) agar potongan lintas kandidat seragam.
* **Audio Mixing 2–3 Lapisan:**
  * Lapisan 1: `narration_master.wav` (`-14 LUFS`).
  * Lapisan 2: Audio alam lokal dari `assets/ambience/` (di-loop mulus pada `-27 dB`, fade-in 1.5s, fade-out 2.0s; jika folder kosong, auto-generate *soft pink-noise forest ambience* via numpy/FFmpeg agar tidak pernah error).
  * Lapisan 3 (opsional dari `assets/music/`): Musik dokumenter lembut (`-23 dB`) dengan FFmpeg **`sidechaincompress`** (*auto-ducking*) mengikuti suara narasi.
* **Deliverables Lengkap:**
  * `output/{YYYYMMDD}_{slug}/{slug}_1440p.mp4` (H.264 `1440x2560`, audio AAC `192k 48kHz`, subtitle `.ass` ter-burn bersih).
  * `output/{YYYYMMDD}_{slug}/cover.jpg` (1 frame tajam dari `hook_behavior` tanpa subtitle, `1440x2560`).
  * `output/{YYYYMMDD}_{slug}/metadata.json` (judul, deskripsi, hashtag, spesies, daftar `video_id`, rata-rata skor bersih, model Vision/Script/TTS yang dipakai, durasi, encoder).
* **Windows File-Lock Safe Cleanup:** Seluruh `subprocess` wajib memakai list argumen (`shell=False`), melacak PID aktif untuk `FORCE STOP`, dan membersihkan `temp/{job_id}` memakai `safe_cleanup()` dengan 5x retry (`0.5s` delay) terhadap `PermissionError` Windows.

---

## 8. DESAIN DASHBOARD: HIGH-CONTRAST NEON (`app/static/index.html`)

Bangun halaman kontrol tunggal (HTML5 + Tailwind CSS CDN + Vanilla JS + WebSocket `/ws/live` auto-reconnect) dengan estetika **High-Contrast Neon**:

### Palet Warna Wajib (Nilai Hex Eksplisit)
* **Canvas Background:** `#06080D` (Deep Obsidian)
* **Surface / Card Panels:** `#0D121F` ber-border `1px solid rgba(0, 245, 212, 0.22)` + `backdrop-filter: blur(8px)`
* **Primary Neon Accent:** `#00F5D4` (Electric Cyan) — header, progress bar, border fokus
* **Active / Pass / Start:** `#39FF14` (Neon Lime) — tombol Start, status `ACTIVE`, lolos >= 50%
* **Warning / Cooldown / Local Fallback:** `#FFB800` (Neon Amber) — tombol Stop After Current, `COOLDOWN [detik]`, status `LOCAL TTS FALLBACK`
* **Alert / Stop / Exhausted:** `#FF2A85` (Alert Magenta) — tombol Force Stop, `EXHAUSTED`, banner Auto-Stop
* **Primary Text:** `#F1F5F9` | **Muted Text:** `#8B9BB4` | **Terminal Font:** `JetBrains Mono` / `Consolas`

### Komponen Utama Dashboard
1. **Top Command Bar:**
   * Judul **AVIAN AUTO STUDIO // 1440P SMART ROUTER** + badge hardware encoder aktif (`NVENC` / `AMF` / `QSV` / `CPU`).
   * **Toggle Switch TTS Mode:** `GEMINI 1-CALL -> LOCAL FALLBACK (KOKORO/EDGE)` vs `STRICT GEMINI TTS ONLY`.
   * **3 Tombol Kontrol Utama:** `▶ START BATCH` (Neon Lime), `⏸ STOP AFTER CURRENT` (Neon Amber), `■ FORCE STOP` (Alert Magenta), plus tombol `+ EXPAND SPECIES (+200)`.
2. **State Banner & Production KPI Row:**
   * Status Engine *real-time* + 4 kartu metrik (**Completed Today**, **Total Completed**, **Skipped Low Footage**, **Pending Species Queue**).
3. **Smart Routing 3-Pool Quota Matrix:**
   * 3 kolom terpisah: **Vision Pool (`3.5/3.1-flash-lite`)**, **Script Pool (`3.8/3.6-flash -> lite`)**, dan **TTS Pool (`3.8-flash-tts` + Indikator Lokal `Kokoro-82M / Edge-TTS`)**.
   * Setiap model menampilkan titik neon status (`ACTIVE`, `COOLDOWN 48s`, atau `EXHAUSTED`) serta jumlah panggilan hari ini.
4. **Live 9:16 Candidate Inspector (Split Panel):**
   * **Kiri:** Pratinjau gambar langsung contact sheet `4x4` 9:16 terakhir yang sedang dinilai Vision Pool.
   * **Kanan:** Nama spesies aktif, kategori, rincian kandidat yang digabung (`Candidate #1: 38% / 32s` + `Candidate #2: 64% / 51s`), dan 2 neon progress bar (`9:16 Cleanliness >= 50%` dan `Accumulated Clean Footage >= 75s`).
5. **Recent Outputs & Live Neon Terminal Console:**
   * Daftar hasil render terbaru lengkap dengan tag engine yang dipakai (`Vision`, `Script`, `TTS`), durasi, skor bersih, dan tombol buka folder output lokal.
   * Konsol log *real-time* berwarna per modul (`[SCOUT]`, `[VISION]`, `[QUOTA]`, `[SCRIPT]`, `[TTS]`, `[WHISPER]`, `[RENDER]`).

---

## 9. SCRIPT LAUNCHER WINDOWS (`start_studio.bat`) & VERIFIKASI AKHIR

1. **`start_studio.bat`** wajib otomatis memeriksa `python` dan `ffmpeg`/`ffprobe` di PATH Windows, membuat `.venv`, menginstal paket dari `requirements.txt`, menyalin `.env.example` ke `.env` bila belum ada, menjalankan `uvicorn app.main:app --host 127.0.0.1 --port 8765`, dan membuka `http://127.0.0.1:8765` di browser default Windows.
2. **Aturan Implementasi Mutlak:** Tulis seluruh kode secara lengkap, modular, dan siap pakai tanpa `TODO`, fungsi kosong, atau *mock data* palsu. Setelah selesai membuat semua file, jalankan `python -m py_compile` pada seluruh file `.py`, verifikasi inisialisasi SQLite `studio.db` + 150 spesies awal, dan pastikan server FastAPI dapat menyala bersih.