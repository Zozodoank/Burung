"""Comprehensive unit and integration test suite for AvianAutoStudio."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from app import (
    CONFIG_PATH,
    get_ubuntu_system_info,
    process_registry,
    run_tracked_subprocess,
    safe_cleanup,
)
from app.db import DatabaseManager
from app.fonts import load_pil_font, resolve_pil_font_path, select_subtitle_font
from app.quota_guard import (
    FALLBACK_AUTO_LOCAL,
    FALLBACK_STRICT_GEMINI,
    STATUS_ACTIVE,
    STATUS_COOLDOWN,
    STATUS_EXHAUSTED,
    GlobalAutoStopError,
    QuotaGuard,
    TTSLocalFallbackRequired,
)
from app.script_tts_engine import ScriptSegment
from app.species_manager import SpeciesManager
from app.subtitle_engine import (
    SubtitleEngine,
    WordTiming,
    align_segments_to_words,
    generate_ass_subtitles,
    group_words_into_phrases,
)
from app.video_renderer import (
    CPU_FALLBACK_ENCODER,
    build_encoder_candidates,
    build_encoder_probe_cmd,
    build_final_ffmpeg_cmd,
    build_shot_ffmpeg_cmd,
    build_titled_thumbnail,
    ensure_nature_ambience_file,
    format_caption_text,
    plan_visual_shots,
    split_segment_into_shot_durations,
)
from app.vision_judge import (
    ACTION_TAGS,
    EvaluatedCandidate,
    UsableClip,
    VisionJudge,
    build_contact_sheet_9x16,
    is_perceptual_duplicate,
    sanitize_vision_payload,
)
from app.youtube_scout import DownloadedClipSegment, YouTubeScout
from data.seed_species import SEED_SPECIES, VALID_CATEGORIES


def _copy_settings(tmp_path: Path) -> Path:
    dest = tmp_path / "settings.json"
    shutil.copy2(CONFIG_PATH, dest)
    return dest


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_seed_species_uniqueness_and_count() -> None:
    assert len(SEED_SPECIES) >= 150
    commons = [s[0].lower() for s in SEED_SPECIES]
    scientifics = [s[1].lower() for s in SEED_SPECIES]
    categories = {s[2] for s in SEED_SPECIES}

    assert len(commons) == len(set(commons)), "Duplicate common_name in SEED_SPECIES"
    assert len(scientifics) == len(set(scientifics)), "Duplicate scientific_name in SEED_SPECIES"
    assert set(VALID_CATEGORIES) == categories


def test_sqlite_wal_seed_crash_recovery_and_round_robin(tmp_path: Path) -> None:
    db_file = tmp_path / "studio.db"
    temp_dir = tmp_path / "temp"
    orphan = temp_dir / "orphan_job_123"
    orphan.mkdir(parents=True)
    (orphan / "stale.tmp").write_text("stale", encoding="utf-8")

    db = DatabaseManager(db_file)
    db.initialize()
    added = db.seed_initial_species()
    assert added == len(SEED_SPECIES)
    assert db.get_species_count() >= 150

    cfg_path = _copy_settings(tmp_path)
    qg = QuotaGuard(db=db, config_path=cfg_path)
    sm = SpeciesManager(db=db, quota_guard=qg)

    # Pick 10 consecutive species and assert no back-to-back category repetition
    picked_categories: list[str] = []
    first_picked = None
    for idx in range(10):
        sp = sm.pick_next_species()
        assert sp is not None
        if idx == 0:
            first_picked = sp
        picked_categories.append(sp["category"])
        if idx > 0:
            assert picked_categories[idx] != picked_categories[idx - 1]
        # Complete all except the first so we can test crash recovery on 'processing'
        if idx > 0:
            db.mark_species_completed(sp["id"], tmp_path / f"out_{idx}")

    assert first_picked is not None
    # Simulate server restart crash recovery
    rec = db.recover_from_crash(temp_dir)
    assert rec["recovered_species"] == 1
    assert rec["cleaned_temp_items"] == 1
    assert not orphan.exists()


def test_quota_guard_shared_state_cooldown_exhaustion_and_auto_stop(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    cfg_path = _copy_settings(tmp_path)

    # Shorten cooldown & pacing for fast unit test
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["cooldown_seconds"] = 1
    for pool in cfg["model_pools"].values():
        for entry in pool:
            entry["min_interval_sec"] = 0.0
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    qg = QuotaGuard(db=db, config_path=cfg_path)

    # 1. Shared state check: gemini-3.5-flash-lite appears in both vision & script
    # Note: realistic Google Free Tier RPM 429 message containing 'free_tier_requests' & 'exceeded your current quota'
    qg.record_failure(
        "vision",
        "gemini-3.5-flash-lite",
        FakeAPIError(
            429,
            "You exceeded your current quota for metric generate_content_free_tier_requests (per minute RPM limit).",
        ),
    )
    snap = qg.get_snapshot()
    vision_35 = next(m for m in snap["pools"]["vision"] if m["id"] == "gemini-3.5-flash-lite")
    script_35 = next(m for m in snap["pools"]["script"] if m["id"] == "gemini-3.5-flash-lite")
    assert vision_35["status"] == STATUS_COOLDOWN
    assert script_35["status"] == STATUS_COOLDOWN

    # 2. Wait for 1s cooldown to expire, then hit 429 again -> must escalate to EXHAUSTED
    time.sleep(1.1)
    snap2 = qg.get_snapshot()
    assert next(m for m in snap2["pools"]["vision"] if m["id"] == "gemini-3.5-flash-lite")["status"] == STATUS_ACTIVE
    qg.record_failure("vision", "gemini-3.5-flash-lite", FakeAPIError(429, "429 again after cooldown"))
    assert qg.model_states["gemini-3.5-flash-lite"].status == STATUS_EXHAUSTED

    # 3. Exhaust entire TTS pool in auto_local mode -> must NOT trigger Global Auto-Stop
    qg.set_tts_fallback_mode(FALLBACK_AUTO_LOCAL)
    for tts_entry in qg.pools["tts"]:
        qg.record_failure("tts", tts_entry.model_id, FakeAPIError(429, "Daily quota exceeded per day"))
        assert qg.model_states[tts_entry.model_id].status == STATUS_EXHAUSTED
    assert qg.check_global_auto_stop() is None
    assert qg.local_tts_fallback_active is True

    with pytest.raises(TTSLocalFallbackRequired):
        asyncio.run(qg.execute_with_routing("tts", lambda _m: "unused"))

    # 4. Switch to strict_gemini mode -> MUST trigger Global Auto-Stop
    qg.set_tts_fallback_mode(FALLBACK_STRICT_GEMINI)
    assert qg.check_global_auto_stop() == "AUTO-STOPPED: GEMINI TTS QUOTA EXHAUSTED"
    with pytest.raises(GlobalAutoStopError):
        asyncio.run(qg.execute_with_routing("tts", lambda _m: "unused"))

    # 5. Reset back to auto_local and exhaust remaining vision model -> Global Auto-Stop
    qg.set_tts_fallback_mode(FALLBACK_AUTO_LOCAL)
    qg.record_failure("vision", "gemini-3.1-flash-lite", FakeAPIError(429, "RPD limit reached"))
    assert qg.check_global_auto_stop() == "AUTO-STOPPED: VISION POOL QUOTA EXHAUSTED"


def test_contact_sheet_phash_dedup_and_candidate_accumulation(tmp_path: Path) -> None:
    # Create 16 synthetic 16:9 frames with distinct gradients/shapes
    frames_a: list[tuple[float, Path]] = []
    frames_b: list[tuple[float, Path]] = []
    for i in range(16):
        p_a = tmp_path / f"a_{i:02d}.jpg"
        img_a = Image.new("RGB", (640, 360), color=(20 + i * 12, 80, 140))
        d_a = ImageDraw.Draw(img_a)
        d_a.rectangle([200 + i * 5, 40 + i * 8, 420, 300], fill=(240, 200 - i * 8, 50))
        img_a.save(p_a, format="JPEG")
        frames_a.append((10.0 + i * 8.0, p_a))

        p_b = tmp_path / f"b_{i:02d}.jpg"
        img_b = Image.new("RGB", (640, 360), color=(200 - i * 10, 30 + i * 10, 40))
        d_b = ImageDraw.Draw(img_b)
        d_b.ellipse([220, 20 + i * 6, 420, 260], fill=(30, 220, 210))
        d_b.line([210, 340, 430, 20], fill=(255, 255, 255), width=12)
        img_b.save(p_b, format="JPEG")
        frames_b.append((10.0 + i * 8.0, p_b))

    grid_a, hashes_a = build_contact_sheet_9x16(frames_a, tmp_path / "grid_a.jpg")
    grid_a_dup, hashes_a_dup = build_contact_sheet_9x16(frames_a, tmp_path / "grid_a_dup.jpg")
    grid_b, hashes_b = build_contact_sheet_9x16(frames_b, tmp_path / "grid_b.jpg")

    with Image.open(grid_a) as sheet:
        assert sheet.size == (1080, 1920)
    assert grid_a_dup.exists() and grid_b.exists()

    # Identical set must be flagged duplicate; distinct set must not
    assert is_perceptual_duplicate(hashes_a_dup, [hashes_a], max_hamming_distance=8) is True
    assert is_perceptual_duplicate(hashes_b, [hashes_a], max_hamming_distance=8) is False

    # Test clip sanitizer enforces >= 3.5s and de-overlaps
    clean_pct, reasons, clips = sanitize_vision_payload(
        {
            "clean_percentage": 64,
            "reject_reasons": ["brief cage bar at 00:10"],
            "usable_clips": [
                {"start_sec": 12.0, "end_sec": 14.0, "action_tag": "hook_behavior", "visual_quality_score": 8},  # < 3.5s rejected
                {"start_sec": 20.0, "end_sec": 45.0, "action_tag": "hook_behavior", "visual_quality_score": 9},
                {"start_sec": 40.0, "end_sec": 71.0, "action_tag": "foraging_ecology", "visual_quality_score": 8.5},  # overlaps 40..45 -> trimmed to 45..71
            ],
        },
        video_id="vid2",
        video_url="https://youtube.com/watch?v=vid2",
        video_duration=120.0,
        min_continuous_clip_sec=3.5,
    )
    assert clean_pct == 64.0
    assert len(reasons) == 1
    assert len(clips) == 2
    assert round(sum(c.duration for c in clips), 1) == 51.0

    # Test complementary accumulation: Cand #1 (38% / 32s) + Cand #2 (64% / 51s) -> 54.0% / 83s PASS
    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)

    cand1 = EvaluatedCandidate(
        index=1,
        video_id="vid1",
        video_url="https://youtube.com/watch?v=vid1",
        title="Wild Bird 1",
        duration_sec=100.0,
        grid_path=grid_a,
        grid_web_url="/temp/grid_a.jpg",
        clean_percentage=38.0,
        usable_seconds=32.0,
        reject_reasons=["watermark in second half"],
        usable_clips=[
            UsableClip("vid1", "https://youtube.com/watch?v=vid1", 100.0, 10.0, 42.0, "habitat_life", 8.0)
        ],
        verdict="partial_used",
        vision_model_used="gemini-3.5-flash-lite",
    )
    cand2 = EvaluatedCandidate(
        index=2,
        video_id="vid2",
        video_url="https://youtube.com/watch?v=vid2",
        title="Wild Bird 2",
        duration_sec=120.0,
        grid_path=grid_b,
        grid_web_url="/temp/grid_b.jpg",
        clean_percentage=64.0,
        usable_seconds=51.0,
        reject_reasons=[],
        usable_clips=clips,
        verdict="partial_used",
        vision_model_used="gemini-3.5-flash-lite",
    )

    res1 = judge.evaluate_accumulation([cand1])
    assert res1.passed is False
    res2 = judge.evaluate_accumulation([cand1, cand2])
    assert res2.passed is True
    assert res2.total_usable_seconds == 83.0
    assert res2.weighted_clean_percent >= 50.0


def test_youtube_scout_title_filters_and_queries() -> None:
    assert YouTubeScout.is_title_allowed("Harpy Eagle Hunting in the Amazon Rainforest 4K") is False  # 'hunting'
    assert YouTubeScout.is_title_allowed("Harpy Eagle Wild Behavior in Amazon Canopy 4K") is True
    assert YouTubeScout.is_title_allowed("Cute Parrot in Cage Pet Shop Compilation") is False
    assert YouTubeScout.is_title_allowed("Amazing Bird #Shorts") is False

    queries = YouTubeScout.build_queries(
        {"common_name": "Shoebill Stork", "scientific_name": "Balaeniceps rex"}
    )
    assert queries == [
        "Shoebill Stork wildlife documentary 4k",
        "Shoebill Stork wild behavior nature",
        "Balaeniceps rex in the wild",
    ]


def test_whisper_aligner_ass_generator_and_audio_first_shot_planner(tmp_path: Path) -> None:
    segments = [
        ScriptSegment(tag, f"High above the misty emerald canopy this remarkable bird reveals its {tag.replace('_', ' ')} nature with quiet grace today.")
        for tag in ACTION_TAGS
    ]

    # Synthesize realistic Whisper word timings across ~78 seconds
    words: list[WordTiming] = []
    t = 0.2
    for seg in segments:
        for w in seg.text.split():
            words.append(WordTiming(word=w, start=round(t, 2), end=round(t + 0.48, 2)))
            t += 0.52
        t += 0.55  # inter-segment breath pause
    total_dur = round(t + 0.5, 2)

    aligned = align_segments_to_words(segments, words, total_dur)
    assert len(aligned) == 6
    assert aligned[0].seg_start == 0.0
    assert aligned[-1].seg_end == total_dur
    for i in range(6):
        assert aligned[i].seg_duration > 4.0
        if i > 0:
            assert aligned[i].seg_start == aligned[i - 1].seg_end
    assert abs(sum(a.seg_duration for a in aligned) - total_dur) < 0.02

    # Verify phrase grouping (3-5 words per card) & .ass file generation (enlarged font 64, SAME MarginV=430 position)
    phrases = group_words_into_phrases(words, min_words=3, max_words=5)
    assert len(phrases) > 10
    ass_path = generate_ass_subtitles(
        words,
        tmp_path / "subtitles.ass",
        fallback_segments=aligned,
        video_hook="Talons Stronger Than Grizzly Claws",
        cta_overlay="Like for the Eagle · Subscribe for More",
        total_audio_duration=total_dur,
    )
    ass_content = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1440" in ass_content
    assert "PlayResY: 2560" in ass_content
    assert ",64,&H00F5F5F5," in ass_content
    assert ",1,3.0,1.8,2,110,110,430,1" in ass_content
    assert "Style: HookBanner," in ass_content
    assert "Style: CTA," in ass_content
    assert "TALONS STRONGER THAN GRIZZLY CLAWS" in ass_content
    assert "LIKE FOR THE EAGLE" in ass_content

    # Verify shot splitting stays within 3.8-5.5s (<= 6.0s) and matches exact duration
    for seg in aligned:
        shots = split_segment_into_shot_durations(seg.seg_duration)
        assert all(s <= 6.01 for s in shots)
        if seg.seg_duration >= 7.6:
            assert all(s >= 3.79 for s in shots)
        assert abs(sum(shots) - seg.seg_duration) < 0.01
    # Boundary case 11.4s = 3 * 3.8s must keep all shots >= 3.8s
    boundary_shots = split_segment_into_shot_durations(11.4)
    assert all(3.79 <= s <= 5.51 for s in boundary_shots)
    assert abs(sum(boundary_shots) - 11.4) < 0.01

    # Verify visual shot planner across all 6 aligned segments
    fake_clip = tmp_path / "hd.mp4"
    fake_clip.write_bytes(b"0000")
    dl_clips = [
        DownloadedClipSegment(
            file_path=fake_clip,
            video_id="vidA",
            action_tag=tag,
            visual_quality_score=8.5,
            local_start_sec=1.5,
            local_end_sec=20.0,
            source_start_sec=10.0,
            source_end_sec=28.5,
        )
        for tag in ACTION_TAGS
    ]
    planned = plan_visual_shots(aligned, dl_clips)
    assert len(planned) >= 12
    assert abs(sum(p.duration for p in planned) - total_dur) < 0.05

    # Verify procedural pink-noise forest ambience generator when assets/ambience/ is empty
    amb_dir = tmp_path / "ambience"
    amb_file = ensure_nature_ambience_file(amb_dir)
    assert amb_file.exists() and amb_file.stat().st_size > 100_000

    # Verify documentary titled thumbnail generator & ready-to-copy caption formatter
    sample_cover = tmp_path / "cover.jpg"
    Image.new("RGB", (1440, 2560), color=(24, 62, 52)).save(sample_cover, format="JPEG")
    titled_out = build_titled_thumbnail(
        sample_cover,
        tmp_path / "thumbnail_titled.jpg",
        title="Gentle Giants of the Pantanal: The Hyacinth Macaw",
        scientific_name="Anodorhynchus hyacinthinus",
        category="parrot",
        hook_text="Beaks Strong Enough to Crack Coconuts",
    )
    assert titled_out.exists()
    with Image.open(titled_out) as thumb_img:
        assert thumb_img.size == (1440, 2560)

    cap_block, cap_txt = format_caption_text(
        title="Gentle Giants of the Pantanal",
        description="Meet the world's largest flying parrot in the wetlands of Brazil.",
        hashtags=["#HyacinthMacaw", "#WildlifeDocumentary", "#BirdLife"],
    )
    assert "#HyacinthMacaw" in cap_block
    assert "TITLE:" in cap_txt and "CAPTION & HASHTAGS:" in cap_txt


def test_fastapi_server_boot_endpoints_and_websocket() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "AVIAN AUTO STUDIO" in r_home.text
        assert "#06080D" in r_home.text
        assert "#00F5D4" in r_home.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        payload = r_status.json()
        assert payload["kpis"]["total_species"] >= 150
        assert isinstance(payload.get("network_urls"), list)
        assert set(payload["quota"]["pools"].keys()) == {"vision", "script", "tts"}
        assert payload["worker"]["encoder"]["badge"] in {"NVENC", "VAAPI", "AMF", "QSV", "CPU"}
        assert "system" in payload
        assert "python_version" in payload["system"]

        r_health = client.get("/api/system/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["os"] == "Linux" or health["os"]
        assert "ffmpeg_available" in health
        assert "subtitle_font" in health

        # Toggle TTS mode back and forth cleanly (preserving original settings.json)
        orig_settings_text = CONFIG_PATH.read_text(encoding="utf-8")
        orig_mode = payload["quota"]["tts_fallback_mode"]
        other_mode = FALLBACK_STRICT_GEMINI if orig_mode == FALLBACK_AUTO_LOCAL else FALLBACK_AUTO_LOCAL
        try:
            r_toggle = client.post("/api/tts/mode", json={"mode": other_mode})
            assert r_toggle.status_code == 200
            assert r_toggle.json()["tts_fallback_mode"] == other_mode
        finally:
            r_restore = client.post("/api/tts/mode", json={"mode": orig_mode})
            assert r_restore.status_code == 200
            CONFIG_PATH.write_text(orig_settings_text, encoding="utf-8")

        # Test WebSocket /ws/live initial snapshot delivery
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "snapshot"
            assert "quota" in msg["data"]
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["type"] == "pong"


@pytest.mark.skipif(os.name == "nt", reason="POSIX/Ubuntu permission and symlink behavior test")
def test_linux_safe_cleanup_readonly_dirs_and_symlinks(tmp_path: Path) -> None:
    """Verify safe_cleanup deletes read-only nested trees & broken symlinks without altering link targets."""
    external_target = tmp_path / "external_keep.txt"
    external_target.write_text("preserve me", encoding="utf-8")
    os.chmod(external_target, 0o444)

    locked_tree = tmp_path / "locked_job"
    nested = locked_tree / "sub" / "deep"
    nested.mkdir(parents=True)

    ro_file = nested / "frame.jpg"
    ro_file.write_bytes(b"jpegdata")
    os.chmod(ro_file, 0o400)

    symlink_inside = nested / "link_to_external"
    symlink_inside.symlink_to(external_target)

    # Lock directories read+execute only (0o500) to simulate non-writable trees
    os.chmod(nested, 0o500)
    os.chmod(locked_tree / "sub", 0o500)
    os.chmod(locked_tree, 0o500)

    dangling = tmp_path / "broken_symlink"
    dangling.symlink_to(tmp_path / "does_not_exist")

    assert safe_cleanup(locked_tree) is True
    assert not locked_tree.exists()

    assert safe_cleanup(dangling) is True
    assert not dangling.is_symlink()

    # External symlink target MUST remain untouched with original 0o444 mode
    assert external_target.exists()
    assert stat.S_IMODE(external_target.stat().st_mode) == 0o444
    os.chmod(external_target, 0o644)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group termination test")
def test_posix_process_group_termination_kills_child_tree(tmp_path: Path) -> None:
    """Verify FORCE STOP / cancellation kills both subprocess leader and background child processes."""
    pid_file = tmp_path / "child.pid"

    async def _run() -> int:
        cancel = asyncio.Event()
        cmd = [
            "sh",
            "-c",
            f"sleep 60 & echo $! > '{pid_file}'; wait",
        ]
        task = asyncio.create_task(
            run_tracked_subprocess(cmd, timeout=30.0, cancel_event=cancel)
        )
        # Wait until child sleep PID is written
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
            assert time.monotonic() < deadline, "Child process did not emit PID in time"
            await asyncio.sleep(0.05)

        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Confirm child is alive before cancellation
        os.kill(child_pid, 0)

        cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Give kernel a brief moment to reap killed process group
        await asyncio.sleep(0.15)
        return child_pid

    child_pid = asyncio.run(_run())
    assert process_registry.active_pids() == []
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.skipif(os.name == "nt", reason="Ubuntu font discovery test")
def test_ubuntu_font_discovery_and_ass_subtitles(tmp_path: Path) -> None:
    """Verify real Ubuntu TrueType fonts are resolved for Pillow & libass (never Windows 'Segoe UI')."""
    for style in ("bold", "italic", "regular", "mono_bold"):
        fp = resolve_pil_font_path(style)
        assert fp is not None and fp.is_file(), f"No Ubuntu TTF found for style '{style}'"
        font = load_pil_font(size=24, style=style)
        assert isinstance(font, ImageFont.FreeTypeFont)

    font_name, bold_flag = select_subtitle_font()
    assert font_name.lower() != "segoe ui"
    assert bold_flag in (-1, 0)

    ass_path = generate_ass_subtitles(
        [WordTiming("Wild", 0.0, 0.4), WordTiming("eagle", 0.45, 0.9), WordTiming("soars", 0.95, 1.4)],
        tmp_path / "ubuntu_sub.ass",
    )
    text = ass_path.read_text(encoding="utf-8")
    assert f"Style: Default,{font_name},64," in text
    assert "Segoe UI" not in text


def test_ubuntu_encoder_profiles_and_vaapi_ffmpeg_commands(tmp_path: Path) -> None:
    """Verify VA-API, NVENC, QSV, and libx264 FFmpeg command generation for FFmpeg 4.4-8.x."""
    candidates = build_encoder_candidates(vaapi_device="/dev/dri/renderD128")
    codecs = [c.codec for c in candidates]
    assert "h264_nvenc" in codecs
    assert "h264_vaapi" in codecs
    assert "h264_qsv" in codecs
    assert "libx264" in codecs

    vaapi = next(c for c in candidates if c.codec == "h264_vaapi")
    assert vaapi.badge == "VAAPI"
    assert vaapi.output_pix_fmt is None

    # Probe command must test full 1440x2560 resolution with VA-API hwupload and NO yuv420p output pix_fmt
    probe_cmd = build_encoder_probe_cmd(vaapi, target_resolution=(1440, 2560), fps=30, ffmpeg_bin="/usr/bin/ffmpeg")
    assert probe_cmd[0] == "/usr/bin/ffmpeg"
    assert "-vaapi_device" in probe_cmd
    assert probe_cmd.index("-vaapi_device") < probe_cmd.index("-i")
    assert "testsrc2=size=1440x2560:rate=30" in probe_cmd
    assert "format=nv12,hwupload" in probe_cmd
    assert "-level" in probe_cmd and "51" in probe_cmd
    assert "-pix_fmt" not in probe_cmd

    # Pass 1 shot command for VA-API
    shot_cmd = build_shot_ffmpeg_cmd(
        encoder=vaapi,
        clip_path=tmp_path / "clip.mp4",
        trim_start=2.0,
        duration=4.5,
        loop_input=False,
        width=1440,
        height=2560,
        fps=30,
        output_path=tmp_path / "shot_000.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
    )
    vf_arg = shot_cmd[shot_cmd.index("-vf") + 1]
    assert vf_arg.endswith(",format=nv12,hwupload")
    assert "-pix_fmt" not in shot_cmd
    assert "-an" in shot_cmd

    # Pass 2 final render command for VA-API
    final_vaapi = build_final_ffmpeg_cmd(
        encoder=vaapi,
        concat_list_path=tmp_path / "concat.txt",
        master_wav_path=tmp_path / "narration.wav",
        ambience_path=tmp_path / "amb.wav",
        music_path=tmp_path / "mus.mp3",
        local_ass_name="subtitles.ass",
        duration_sec=75.0,
        fps=30,
        mp4_path=tmp_path / "out.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
    )
    fc_vaapi = final_vaapi[final_vaapi.index("-filter_complex") + 1]
    assert "ass=filename='subtitles.ass',format=nv12,hwupload[vout]" in fc_vaapi
    assert "amix=inputs=3:duration=first:dropout_transition=2:normalize=0[aout]" in fc_vaapi
    assert "-pix_fmt" not in final_vaapi

    # Pass 2 final render command for CPU libx264 must include -pix_fmt yuv420p
    final_cpu = build_final_ffmpeg_cmd(
        encoder=CPU_FALLBACK_ENCODER,
        concat_list_path=tmp_path / "concat.txt",
        master_wav_path=tmp_path / "narration.wav",
        ambience_path=tmp_path / "amb.wav",
        music_path=None,
        local_ass_name="subtitles.ass",
        duration_sec=75.0,
        fps=30,
        mp4_path=tmp_path / "out_cpu.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
    )
    assert "-pix_fmt" in final_cpu and "yuv420p" in final_cpu


@pytest.mark.skipif(os.name == "nt", reason="Linux binary detection test")
def test_youtube_scout_detects_linux_js_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify YouTubeScout locates POSIX deno binary (without .exe) on Ubuntu."""
    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_deno = fake_bin_dir / "deno"
    fake_deno.write_text("#!/bin/sh\necho deno 2.0\n", encoding="utf-8")
    os.chmod(fake_deno, 0o755)

    monkeypatch.setenv("PATH", str(fake_bin_dir))
    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    scout = YouTubeScout(db=db)
    detected = scout._detect_js_runtime()
    assert detected == f"deno:{fake_deno.resolve()}"


def test_whisper_cuda_runtime_fallback_to_cpu(tmp_path: Path) -> None:
    """Verify lazy libcudnn/libcublas CUDA errors during transcribe() auto-fallback to CPU/int8."""
    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    engine = SubtitleEngine(db=db)

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float) -> None:
            self.word = word
            self.start = start
            self.end = end

    class _FakeSeg:
        def __init__(self, words: list[_FakeWord]) -> None:
            self.words = words

    class _FailingCudaModel:
        def transcribe(self, *_args, **_kwargs):
            raise RuntimeError("Library libcudnn_ops.so.9 is not found or cannot be loaded")

    class _WorkingCpuModel:
        def transcribe(self, *_args, **_kwargs):
            return (
                [
                    _FakeSeg(
                        [
                            _FakeWord("Wild", 0.1, 0.5),
                            _FakeWord("eagle", 0.6, 1.0),
                            _FakeWord("flies", 1.1, 1.5),
                            _FakeWord("over", 1.6, 2.0),
                            _FakeWord("green", 2.1, 2.5),
                            _FakeWord("forest", 2.6, 3.0),
                        ]
                    )
                ],
                None,
            )

    def _fake_load(*, force_cpu: bool = False):
        if force_cpu:
            engine._model = _WorkingCpuModel()
            engine._device_label = "small.en (cpu/int8)"
            return engine._model, engine._device_label
        engine._model = _FailingCudaModel()
        engine._device_label = "small.en (cuda/float16)"
        return engine._model, engine._device_label

    engine._load_whisper_model = _fake_load  # type: ignore[method-assign]

    segments = [ScriptSegment(tag, f"Wild eagle flies over green forest {tag}") for tag in ACTION_TAGS]
    wav_dummy = tmp_path / "narration.wav"
    wav_dummy.write_bytes(b"RIFF0000")

    res = asyncio.run(
        engine.transcribe_and_align(
            master_wav_path=wav_dummy,
            total_audio_duration=24.0,
            script_segments=segments,
            output_ass_path=tmp_path / "fallback.ass",
        )
    )
    assert res.whisper_device == "small.en (cpu/int8)"
    assert res.ass_path.exists()
    assert len(res.aligned_segments) == 6
    assert len(res.words) == 6


@pytest.mark.skipif(os.name == "nt", reason="Ubuntu headless server check")
def test_headless_open_folder_returns_clean_400(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify open-folder returns an informative HTTP 400 (not 500 or hang) on headless Ubuntu servers."""
    from fastapi.testclient import TestClient

    from app import OUTPUT_DIR
    from app.main import app, studio

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    test_out_dir = OUTPUT_DIR / "_pytest_headless_check"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    fake_mp4 = test_out_dir / "sample.mp4"
    fake_cover = test_out_dir / "cover.jpg"
    fake_meta = test_out_dir / "metadata.json"
    fake_mp4.write_bytes(b"00")
    fake_cover.write_bytes(b"00")
    fake_meta.write_text("{}", encoding="utf-8")

    render_id = None
    try:
        with TestClient(app) as client:
            info = get_ubuntu_system_info()
            assert info["headless"] is True

            render_id = studio.db.record_render_history(
                species_id=1,
                mp4_path=fake_mp4,
                metadata_path=fake_meta,
                cover_path=fake_cover,
                duration_sec=10.0,
                clean_score_avg=80.0,
                candidates_used=1,
                vision_model_used="test",
                script_model_used="test",
                tts_engine_used="test",
                encoder_used="libx264",
            )
            resp = client.post(f"/api/outputs/{render_id}/open-folder")
            assert resp.status_code == 400
            assert "headless" in resp.json()["detail"].lower()
    finally:
        if render_id is not None:
            conn = studio.db._connect()
            try:
                conn.execute("DELETE FROM render_history WHERE id = ?", (render_id,))
            finally:
                conn.close()
        safe_cleanup(test_out_dir)


def test_whisper_audio_loader_bypasses_pyav_and_resamples_16k(tmp_path: Path) -> None:
    """Verify 48kHz WAV is decoded to 16kHz mono float32 ndarray via soundfile+scipy (PyAV 19 safe)."""
    import numpy as np
    import soundfile as sf

    wav_48k = tmp_path / "narr_48k.wav"
    samples = np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, 1.0, 48000, endpoint=False)).astype(np.float32)
    stereo = np.stack([samples, samples], axis=1)
    sf.write(str(wav_48k), stereo, 48000, subtype="PCM_16")

    arr = SubtitleEngine._load_whisper_audio_input(wav_48k)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert abs(len(arr) - 16000) <= 2


def test_youtube_scout_resolves_relative_cookies_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify relative YTDLP_COOKIES_FILE resolves against PROJECT_ROOT cleanly."""
    from app import PROJECT_ROOT

    dummy_cookie = PROJECT_ROOT / "_pytest_dummy_cookies.txt"
    dummy_cookie.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    try:
        monkeypatch.setenv("YTDLP_COOKIES_FILE", dummy_cookie.name)
        monkeypatch.delenv("YTDLP_COOKIES_BROWSER", raising=False)
        db = DatabaseManager(tmp_path / "studio.db")
        db.initialize()
        scout = YouTubeScout(db=db)
        cmd = scout._ytdlp_base_cmd()
        assert "--cookies" in cmd
        assert cmd[cmd.index("--cookies") + 1] == str(dummy_cookie)
    finally:
        safe_cleanup(dummy_cookie)


def test_dynamic_hook_cta_rotation_and_fallbacks(tmp_path: Path) -> None:
    """Verify dynamic hook & CTA archetypes rotate without consecutive repetition and always enforce CTA."""
    from app.script_tts_engine import (
        CTA_ANGLES,
        HOOK_ARCHETYPES,
        ScriptTTSEngine,
        _build_fallback_cta_overlay,
        _build_fallback_thumbnail_hook,
        _ensure_closing_has_cta,
        _sanitize_short_overlay,
    )

    assert len(HOOK_ARCHETYPES) >= 6
    assert len(CTA_ANGLES) >= 4

    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    eng = ScriptTTSEngine(db=db, quota_guard=qg)

    prev_hook = None
    prev_cta = None
    seen_hooks: set[str] = set()
    for _ in range(12):
        hook, cta = eng._pick_dynamic_styles()
        assert hook[0] != prev_hook
        assert cta[0] != prev_cta
        prev_hook = hook[0]
        prev_cta = cta[0]
        seen_hooks.add(hook[0])
    assert len(seen_hooks) >= 3

    species = {"common_name": "Peregrine Falcon", "scientific_name": "Falco peregrinus", "category": "raptor"}
    closing = _ensure_closing_has_cta("The falcon vanishes over the cliff.", species)
    assert "like" in closing.lower() and "subscribe" in closing.lower()

    thumb_hook = _build_fallback_thumbnail_hook(species, "Built for 240 mph dives. Watch closely.")
    assert 3 <= len(thumb_hook.split()) <= 6
    cta_badge = _build_fallback_cta_overlay(species, "wonder_invite")
    assert "LIKE" in cta_badge and "SUBSCRIBE" in cta_badge
    assert _sanitize_short_overlay(' "Too many words in this super long banner hook here" ', max_words=5) == "Too many words in this"


def test_job_cost_tracker_and_db_cost_persistence(tmp_path: Path) -> None:
    """Verify per-job Gemini API cost calculation (Vision + Script + TTS + Local) and SQLite KPIs."""
    from types import SimpleNamespace

    from app.cost_tracker import JobCostTracker

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tracker = JobCostTracker(pricing_config=cfg.get("api_pricing"))

    # 1. Vision call: 1,500 input, 400 output on gemini-3.5-flash-lite ($0.30/1M in, $2.50/1M out)
    fake_vision_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=1500,
            cached_content_token_count=0,
            candidates_token_count=400,
            thoughts_token_count=0,
            candidates_tokens_details=None,
        )
    )
    v_cost = tracker.record_response(stage="vision", model_id="gemini-3.5-flash-lite", response=fake_vision_resp)
    expected_v = (1500 / 1_000_000) * 0.30 + (400 / 1_000_000) * 2.50
    assert abs(v_cost.total_cost_usd - expected_v) < 1e-6

    # 2. Script call: 600 input, 350 text output, 150 thoughts on gemini-3.8-flash ($0.75/1M in, $3.75/1M out)
    fake_script_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=600,
            cached_content_token_count=0,
            candidates_token_count=350,
            thoughts_token_count=150,
            candidates_tokens_details=None,
        )
    )
    s_cost = tracker.record_response(stage="script", model_id="gemini-3.8-flash", response=fake_script_resp)
    expected_s = (600 / 1_000_000) * 0.75 + ((350 + 150) / 1_000_000) * 3.75
    assert abs(s_cost.total_cost_usd - expected_s) < 1e-6

    # 3. TTS call: 300 input, 2,000 audio output on gemini-3.8-flash-tts ($0.50/1M in, $9.00/1M audio out)
    fake_tts_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=300,
            cached_content_token_count=0,
            candidates_token_count=2000,
            thoughts_token_count=0,
            candidates_tokens_details=[SimpleNamespace(modality="AUDIO", token_count=2000)],
        )
    )
    t_cost = tracker.record_response(
        stage="tts",
        model_id="gemini-3.8-flash-tts",
        response=fake_tts_resp,
        audio_duration_sec=80.0,
    )
    expected_t = (300 / 1_000_000) * 0.50 + (2000 / 1_000_000) * 9.00
    assert abs(t_cost.total_cost_usd - expected_t) < 1e-6
    assert t_cost.audio_output_tokens == 2000

    summary = tracker.summary()
    assert summary["total_api_calls"] == 3
    assert summary["total_input_tokens"] == 2400
    assert summary["total_output_tokens"] == 2900
    assert abs(summary["total_cost_usd"] - (expected_v + expected_s + expected_t)) < 1e-5
    assert summary["total_cost_idr"] > 0
    assert set(summary["by_stage"].keys()) == {"vision", "script", "tts"}

    # 4. Local free TTS tracker should record $0.00
    local_tracker = JobCostTracker(pricing_config=cfg.get("api_pricing"))
    local_entry = local_tracker.record_local_free(stage="tts", engine="kokoro-82m")
    assert local_entry.total_cost_usd == 0.0

    # 5. SQLite persistence & KPI aggregation
    db = DatabaseManager(tmp_path / "cost_studio.db")
    db.initialize()
    db.seed_initial_species()
    mp4 = tmp_path / "eagle.mp4"
    meta = tmp_path / "metadata.json"
    cover = tmp_path / "cover.jpg"
    mp4.write_bytes(b"00")
    cover.write_bytes(b"00")
    meta.write_text(json.dumps({"title": "Test", "api_cost": summary}), encoding="utf-8")

    rid = db.record_render_history(
        species_id=1,
        mp4_path=mp4,
        metadata_path=meta,
        cover_path=cover,
        duration_sec=80.0,
        clean_score_avg=72.0,
        candidates_used=1,
        vision_model_used="gemini-3.5-flash-lite",
        script_model_used="gemini-3.8-flash",
        tts_engine_used="gemini-3.8-flash-tts",
        encoder_used="libx264",
        api_cost_summary=summary,
    )
    assert rid > 0
    kpis = db.get_kpis()
    assert abs(kpis["api_cost_today_usd"] - summary["total_cost_usd"]) < 1e-5
    assert abs(kpis["avg_cost_per_job_usd"] - summary["total_cost_usd"]) < 1e-5
    recent = db.get_recent_outputs(5)
    assert len(recent) == 1
    assert abs(recent[0]["api_cost_usd"] - summary["total_cost_usd"]) < 1e-5
    assert recent[0]["api_tokens_in"] == 2400
    assert recent[0]["api_tokens_out"] == 2900


def test_zero_leak_frame_carving_blank_detection_and_fail_closed_parser(tmp_path: Path) -> None:
    """Verify blank detection, fail-closed tile audit parsing, and clean-span carving around dirty frames."""
    from app.vision_judge import (
        build_audit_sheet_9x16,
        carve_clean_spans_from_verdicts,
        is_blank_or_dark_frame,
    )

    # 1. Local blank/dark detector catches solid black screens & flat cards, passes rich frames
    black_img = tmp_path / "black.jpg"
    Image.new("RGB", (270, 480), color=(2, 2, 2)).save(black_img, format="JPEG")
    assert is_blank_or_dark_frame(black_img) is True

    rich_img = tmp_path / "bird.jpg"
    im = Image.new("RGB", (270, 480), color=(40, 95, 50))
    d = ImageDraw.Draw(im)
    d.ellipse([50, 120, 220, 340], fill=(210, 180, 90))
    im.save(rich_img, format="JPEG")
    assert is_blank_or_dark_frame(rich_img) is False

    # 2. 5x5 contact sheet preserves exact 1080x1920 size; audit sheet composes cleanly
    frames_25 = [(float(i * 4), rich_img) for i in range(25)]
    sheet_25, hashes_25 = build_contact_sheet_9x16(frames_25, tmp_path / "grid25.jpg")
    with Image.open(sheet_25) as s25:
        assert s25.size == (1080, 1920)
    assert len(hashes_25) == 25

    audit_sheet = build_audit_sheet_9x16([rich_img, black_img, rich_img], tmp_path / "audit.jpg")
    assert audit_sheet.exists()

    # 3. Fail-closed parser: missing tile, human=True, text=True, or has_bird=False MUST reject
    parsed = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {"tile": 1, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": True, "reason": ""},
                {"tile": 2, "clean": True, "has_human": True, "has_text_or_graphic": False, "has_bird": True, "reason": "man in hat"},
                {"tile": 3, "clean": True, "has_human": False, "has_text_or_graphic": True, "has_bird": True, "reason": "text overlay"},
                {"tile": 4, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": False, "reason": "coin only"},
                # tile 5 intentionally omitted -> MUST fail closed!
            ]
        },
        tile_count=5,
    )
    assert [v.clean for v in parsed] == [True, False, False, False, False]
    assert parsed[1].has_human is True
    assert parsed[2].has_text_or_graphic is True
    assert parsed[4].reason == "unverified_missing_tile"

    # 4. Clean span carving amputates dirty middle section with 0.65s inward safety margin
    # 12 frames spaced 2.0s apart across [0.0, 24.0]: dirty at indices 4, 5 (9.0s, 11.0s)
    timestamps = [1.0 + i * 2.0 for i in range(12)]
    flags = [True, True, True, True, False, False, True, True, True, True, True, True]
    spans = carve_clean_spans_from_verdicts(
        timestamps,
        flags,
        clip_start=0.0,
        clip_end=24.0,
        step_sec=2.0,
        min_span_sec=3.5,
        dirty_boundary_margin_sec=0.65,
    )
    assert len(spans) == 2
    # Left span stops safely BEFORE dirty frame at 9.0s (<= 7.0 - 0.65 = 6.35)
    assert spans[0] == (0.0, 6.35)
    # Right span starts safely AFTER dirty frame at 11.0s (>= 13.0 + 0.65 = 13.65)
    assert spans[1] == (13.65, 24.0)
