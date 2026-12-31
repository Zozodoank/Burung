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

    # 5. Reset back to auto_local and exhaust all remaining vision models (with no Aivene key) -> Global Auto-Stop
    qg.set_tts_fallback_mode(FALLBACK_AUTO_LOCAL)
    for v_entry in qg.pools["vision"]:
        if qg.model_states[v_entry.model_id].status != STATUS_EXHAUSTED:
            qg.record_failure("vision", v_entry.model_id, FakeAPIError(429, "RPD limit reached"))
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

    # Test complementary accumulation with anti-repeat >= 110s target:
    # Cand #1 (38% / 32s) + Cand #2 (64% / 51s) -> 83s (< 110s) still insufficient;
    # adding Cand #3 (72% / 42s) -> 125s & 60.0% weighted clean -> PASS
    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)

    cand1 = EvaluatedCandidate(
        index=1,
        video_id="vid1",
        video_url="https://youtube.com/watch?v=vid1",
        title="Wild Bird 1",
        duration_sec=180.0,
        grid_path=grid_a,
        grid_web_url="/temp/grid_a.jpg",
        clean_percentage=38.0,
        usable_seconds=32.0,
        reject_reasons=["watermark in second half"],
        usable_clips=[
            UsableClip("vid1", "https://youtube.com/watch?v=vid1", 180.0, 10.0, 42.0, "habitat_life", 8.0)
        ],
        verdict="partial_used",
        vision_model_used="gemini-3.5-flash-lite",
    )
    cand2 = EvaluatedCandidate(
        index=2,
        video_id="vid2",
        video_url="https://youtube.com/watch?v=vid2",
        title="Wild Bird 2",
        duration_sec=200.0,
        grid_path=grid_b,
        grid_web_url="/temp/grid_b.jpg",
        clean_percentage=64.0,
        usable_seconds=51.0,
        reject_reasons=[],
        usable_clips=clips,
        verdict="partial_used",
        vision_model_used="gemini-3.5-flash-lite",
    )
    cand3 = EvaluatedCandidate(
        index=3,
        video_id="vid3",
        video_url="https://youtube.com/watch?v=vid3",
        title="Wild Bird 3",
        duration_sec=220.0,
        grid_path=grid_b,
        grid_web_url="/temp/grid_b.jpg",
        clean_percentage=72.0,
        usable_seconds=42.0,
        reject_reasons=[],
        usable_clips=[
            UsableClip("vid3", "https://youtube.com/watch?v=vid3", 220.0, 15.0, 57.0, "physical_detail", 9.0)
        ],
        verdict="partial_used",
        vision_model_used="gemini-3.5-flash-lite",
    )

    res1 = judge.evaluate_accumulation([cand1])
    assert res1.passed is False
    res2 = judge.evaluate_accumulation([cand1, cand2])
    assert res2.passed is False
    assert res2.total_usable_seconds == 83.0
    res3 = judge.evaluate_accumulation([cand1, cand2, cand3])
    assert res3.passed is True
    assert res3.total_usable_seconds == 125.0
    assert res3.weighted_clean_percent >= 50.0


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

    # Verify visual shot planner across all 6 aligned segments using 6 distinct HD clips
    dl_clips: list[DownloadedClipSegment] = []
    for idx, tag in enumerate(ACTION_TAGS):
        clip_path = tmp_path / f"hd_{idx}.mp4"
        clip_path.write_bytes(b"0000")
        dl_clips.append(
            DownloadedClipSegment(
                file_path=clip_path,
                video_id=f"vidA_{idx}",
                action_tag=tag,
                visual_quality_score=8.5,
                local_start_sec=1.5,
                local_end_sec=20.0,
                source_start_sec=10.0 + idx * 25.0,
                source_end_sec=28.5 + idx * 25.0,
            )
        )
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

    from app.main import app, studio

    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "AVIAN AUTO STUDIO" in r_home.text
        assert "#06080D" in r_home.text
        assert "#00F5D4" in r_home.text
        # Commercial UI guard: production API costs hidden, commercial Rp 1.500/job tariff visible
        assert "Rp 1.500" in r_home.text
        assert "API Cost" not in r_home.text
        assert "Avg/job" not in r_home.text
        assert 'value="COST"' not in r_home.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        payload = r_status.json()
        assert payload["kpis"]["total_species"] >= 150
        assert payload["kpis"]["tariff_per_job_idr"] == 1500
        assert "billing_today_idr" in payload["kpis"]
        assert "billing_total_idr" in payload["kpis"]
        assert not any(k.startswith(("api_cost_", "avg_cost_")) for k in payload["kpis"])
        assert "active_job_cost" not in payload["worker"]
        assert all(str(l.get("module", "")).upper() != "COST" for l in payload.get("logs", []))
        assert isinstance(payload.get("network_urls"), list)
        assert set(payload["quota"]["pools"].keys()) == {"vision", "script", "tts"}
        assert payload["worker"]["encoder"]["badge"] in {"NVENC", "VAAPI", "AMF", "QSV", "CPU"}
        assert "system" in payload
        assert "python_version" in payload["system"]

        # Verify commercial sanitizers strip all internal production costs & tokens
        sanitized_out = studio.sanitize_output_for_client(
            {
                "id": 1,
                "common_name": "Kingfisher",
                "api_cost_usd": 0.0123,
                "api_cost_idr": 202.0,
                "api_tokens_in": 90000,
                "api_tokens_out": 5000,
                "api_cost_breakdown": {"total_cost_usd": 0.0123},
            }
        )
        assert sanitized_out["job_tariff_idr"] == 1500
        assert "api_cost_usd" not in sanitized_out
        assert "api_cost_idr" not in sanitized_out
        assert "api_tokens_in" not in sanitized_out
        assert "api_cost_breakdown" not in sanitized_out
        assert studio.sanitize_log_for_client({"module": "COST", "message": "Job API Cost $0.01"}) is None
        cleaned_legacy_log = studio.sanitize_log_for_client(
            {"module": "RENDER", "message": "DELIVERED (Encoder: h264 | Cost: $0.0123)."}
        )
        assert cleaned_legacy_log is not None and "$0.0123" not in cleaned_legacy_log["message"]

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
    # Verify audit sheet uses pure zero-badge tiles (no yellow #01 badge painted on top-left corner of tile 1)
    with Image.open(audit_sheet) as a_img:
        top_left_px = a_img.getpixel((14, 14))
        assert not (top_left_px[0] > 200 and top_left_px[1] > 160 and top_left_px[2] < 80)

    # 3. Fail-closed parser: missing tile, human=True, text=True, has_bird=False, has_bird_face=False, or face_cropped=True MUST reject
    # Also verify bare JSON list format is accepted cleanly
    bare_parsed = VisionJudge.parse_tile_audit_payload(
        [{"tile": 1, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True, "face_cropped": False, "reason": ""}],
        tile_count=1,
    )
    assert len(bare_parsed) == 1 and bare_parsed[0].clean is True
    parsed = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {"tile": 1, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True, "face_cropped": False, "reason": ""},
                {"tile": 2, "clean": True, "has_human": True, "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True, "face_cropped": False, "reason": "man in hat"},
                {"tile": 3, "clean": True, "has_human": False, "has_text_or_graphic": True, "has_bird": True, "has_bird_face": True, "face_cropped": False, "reason": "text overlay"},
                {"tile": 4, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": False, "has_bird_face": False, "face_cropped": False, "reason": "coin only"},
                {"tile": 5, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": True, "has_bird_face": False, "face_cropped": False, "reason": "talons only"},
                {"tile": 6, "clean": True, "has_human": False, "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True, "face_cropped": True, "reason": "beak sliced by edge"},
                # tile 7 intentionally omitted -> MUST fail closed!
            ]
        },
        tile_count=7,
    )
    assert [v.clean for v in parsed] == [True, False, False, False, False, False, False]
    assert parsed[1].has_human is True
    assert parsed[2].has_text_or_graphic is True
    assert parsed[4].has_bird_face is False
    assert parsed[5].face_cropped is True
    assert parsed[6].reason == "unverified_missing_tile"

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


def test_non_repeating_shot_planner_never_wraps_or_overlaps(tmp_path: Path) -> None:
    """Verify plan_visual_shots_with_reserve strictly forbids wrapping, overlaps, and reserve collisions."""
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import (
        InsufficientUniqueFootageError,
        estimate_effective_unique_footage_sec,
        plan_visual_shots_with_reserve,
        pop_fresh_reserve_span,
    )

    aligned = [
        AlignedSegment(
            action_tag=tag,
            text=f"Segment narration for {tag}",
            seg_start=round(i * 11.0, 2),
            seg_end=round((i + 1) * 11.0, 2),
        )
        for i, tag in enumerate(ACTION_TAGS)
    ]  # Total narration = 66.0s

    # Supply 6 distinct clips x 18.0s = 108.0s total unique footage
    clips: list[DownloadedClipSegment] = []
    for idx, tag in enumerate(ACTION_TAGS):
        fp = tmp_path / f"clip_{idx}.mp4"
        fp.write_bytes(b"00")
        clips.append(
            DownloadedClipSegment(
                file_path=fp,
                video_id=f"vid_{idx}",
                action_tag=tag,
                visual_quality_score=8.5,
                local_start_sec=0.0,
                local_end_sec=18.0,
                source_start_sec=10.0,
                source_end_sec=28.0,
            )
        )

    assert estimate_effective_unique_footage_sec(clips) > 100.0
    planned, reserve = plan_visual_shots_with_reserve(aligned, clips)
    assert abs(sum(p.duration for p in planned) - 66.0) < 0.05
    assert sum(r.duration for r in reserve) >= 35.0

    # Check ZERO overlap across ALL planned shots + reserve intervals on every file
    intervals_by_file: dict[str, list[tuple[float, float, str]]] = {}
    for p in planned:
        assert p.trim_start + p.duration <= p.clip.local_end_sec + 0.02
        intervals_by_file.setdefault(str(p.clip.file_path), []).append(
            (p.trim_start, round(p.trim_start + p.duration, 3), "planned")
        )
    for r in reserve:
        intervals_by_file.setdefault(str(r.file_path), []).append(
            (r.local_start_sec, r.local_end_sec, "reserve")
        )

    for fkey, ivs in intervals_by_file.items():
        ivs.sort(key=lambda x: x[0])
        for a, b in zip(ivs, ivs[1:]):
            assert b[0] >= a[1] + 0.10, f"Overlap or missing gap on {fkey}: {a} vs {b}"

    # Verify pop_fresh_reserve_span consumes strictly forward without repeating and stops when dry
    popped_spans: list[tuple[str, float, float]] = []
    while True:
        item = pop_fresh_reserve_span(reserve, 4.5, preferred_action_tag="hook_behavior")
        if item is None:
            break
        r_clip, r_start = item
        popped_spans.append((str(r_clip.file_path), r_start, round(r_start + 4.5, 3)))
    assert len(popped_spans) >= 5
    # Verify no two popped reserve spans overlap
    by_f: dict[str, list[tuple[float, float]]] = {}
    for fk, s, e in popped_spans:
        by_f.setdefault(fk, []).append((s, e))
    for fk, ivs in by_f.items():
        ivs.sort()
        for a, b in zip(ivs, ivs[1:]):
            assert b[0] >= a[1] + 0.10

    # Verify InsufficientUniqueFootageError is raised when narration exceeds unique footage (NEVER wraps!)
    short_clips = clips[:2]  # Only 36.0s total vs 66.0s narration
    with pytest.raises(InsufficientUniqueFootageError):
        plan_visual_shots_with_reserve(aligned, short_clips)

    # Verify duplicate overlapping segments on the SAME file are de-overlapped cleanly
    dup_same_file = [
        DownloadedClipSegment(clips[0].file_path, "v1", "hook_behavior", 9.0, 0.0, 15.0, 0.0, 15.0),
        DownloadedClipSegment(clips[0].file_path, "v1", "habitat_life", 8.0, 0.0, 15.0, 0.0, 15.0),
    ]
    assert estimate_effective_unique_footage_sec(dup_same_file) < 15.0


def test_perceptual_shot_dedup_and_cross_clip_replay_filter(tmp_path: Path) -> None:
    """Verify perceptual phash deduplication catches replayed B-roll scenes across shots and clips."""
    from app.vision_judge import (
        compute_image_phash,
        filter_cross_clip_duplicate_frames,
        find_duplicate_shot_indices,
    )

    def _draw_scene(path: Path, kind: str) -> Path:
        im = Image.new("RGB", (270, 480), color=(20, 40, 30))
        d = ImageDraw.Draw(im)
        if kind == "scene_a":
            d.rectangle([0, 0, 270, 220], fill=(30, 120, 200))
            d.ellipse([40, 150, 230, 390], fill=(220, 170, 40))
            d.polygon([(30, 460), (140, 240), (250, 460)], fill=(15, 70, 25))
        elif kind == "scene_a_replay":
            # Same scene with slight compression / luminance shift (simulated B-roll replay)
            d.rectangle([0, 0, 270, 220], fill=(34, 124, 204))
            d.ellipse([42, 152, 231, 391], fill=(224, 173, 44))
            d.polygon([(30, 460), (140, 240), (250, 460)], fill=(18, 72, 28))
        elif kind == "scene_b":
            d.rectangle([0, 0, 270, 480], fill=(180, 60, 40))
            for y in range(20, 460, 55):
                d.rectangle([20, y, 250, y + 25], fill=(240, 240, 220))
        else:  # scene_c
            d.rectangle([0, 0, 270, 480], fill=(230, 230, 235))
            d.line([(0, 0), (270, 480)], fill=(10, 10, 15), width=26)
            d.line([(270, 0), (0, 480)], fill=(10, 10, 15), width=26)
            d.ellipse([85, 180, 185, 280], fill=(20, 160, 90))
        im.save(path, format="JPEG", quality=92)
        return path

    ha = compute_image_phash(_draw_scene(tmp_path / "a.jpg", "scene_a"))
    ha_rep = compute_image_phash(_draw_scene(tmp_path / "a_rep.jpg", "scene_a_replay"))
    hb = compute_image_phash(_draw_scene(tmp_path / "b.jpg", "scene_b"))
    hc = compute_image_phash(_draw_scene(tmp_path / "c.jpg", "scene_c"))
    assert ha is not None and ha_rep is not None and hb is not None and hc is not None

    # Shot #2 replays Shot #0; Shots #1 and #3 are genuinely distinct
    dup_map = find_duplicate_shot_indices(
        {
            0: [ha, ha, ha],
            1: [hb, hb, hb],
            2: [ha_rep, ha_rep, ha_rep],
            3: [hc, hc, hc],
        }
    )
    assert dup_map == {2: 0}

    # Cross-clip replay filter: clip #0 keeps continuous identical frames; clip #1 replay of clip #0 is dropped
    filtered_flags, dup_count = filter_cross_clip_duplicate_frames(
        [[ha, ha, ha], [hb, ha_rep, hc]],
        [[True, True, True], [True, True, True]],
        strict_hamming=6,
    )
    assert filtered_flags[0] == [True, True, True]
    assert filtered_flags[1] == [True, False, True]
    assert dup_count == 1


def test_source_duration_thresholds_and_adaptive_script_word_budget(tmp_path: Path) -> None:
    """Verify >= 150s source duration filter, settings thresholds, and adaptive script word budget."""
    from app.script_tts_engine import ScriptTTSEngine, compute_script_word_budget

    assert YouTubeScout.is_source_duration_allowed(49.0) is False
    assert YouTubeScout.is_source_duration_allowed(120.0) is False
    assert YouTubeScout.is_source_duration_allowed(149.9) is False
    assert YouTubeScout.is_source_duration_allowed(150.0) is True
    assert YouTubeScout.is_source_duration_allowed(420.0) is True
    assert YouTubeScout.is_source_duration_allowed(900.0) is True
    assert YouTubeScout.is_source_duration_allowed(901.0) is False

    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)
    assert judge.min_source_video_duration_sec == 150.0
    assert judge.target_clean_duration_sec == 110.0
    assert judge.min_verified_clean_sec == 50.0
    assert judge.min_output_duration_sec == 50.0

    lo_short, hi_short, seg_lo_s, seg_hi_s = compute_script_word_budget(55.0)
    lo_long, hi_long, seg_lo_l, seg_hi_l = compute_script_word_budget(82.0)
    assert 72 <= lo_short < hi_short <= 98
    assert 115 <= lo_long < hi_long <= 145
    assert hi_short < lo_long
    assert seg_hi_s < seg_hi_l

    eng = ScriptTTSEngine(db=db, quota_guard=qg)
    sp = {"common_name": "Harpy Eagle", "scientific_name": "Harpia harpyja", "category": "raptor"}
    prompt_short = eng._build_script_prompt(
        sp,
        hook_archetype=("shocking_stat", "Open with a stat."),
        cta_angle=("wonder_invite", "Invite like & subscribe."),
        target_duration_sec=55.0,
    )
    assert f"between {lo_short} and {hi_short} words" in prompt_short
    assert "scenes never repeat" in prompt_short


def test_render_fresh_reserve_only_replacement_and_abort_when_dry(tmp_path: Path) -> None:
    """End-to-end FFmpeg test: replace dirty/duplicate shots ONLY from fresh reserve, abort if reserve dry."""
    import subprocess

    import imagehash
    import numpy as np
    import soundfile as sf

    from app import OUTPUT_DIR, resolve_binary
    from app.script_tts_engine import DocumentaryScript
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import DirtyFootageRejectedError, VideoRenderer

    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available")

    # Build 2 distinct synthetic 12-second 360x640 test clips via FFmpeg (fast < 1s)
    clip_a = tmp_path / "src_a.mp4"
    clip_b = tmp_path / "src_b.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=15:duration=12", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip_a)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "smptebars=size=360x640:rate=15:duration=12", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip_b)],
        check=True,
        capture_output=True,
    )

    # Build 8s master narration WAV + minimal .ass
    wav_path = tmp_path / "narr.wav"
    sr = 24000
    t = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.1 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")
    ass_path = generate_ass_subtitles(
        [WordTiming("Wild", 0.2, 1.0), WordTiming("eagle", 1.2, 2.2), WordTiming("flies", 2.4, 3.5)],
        tmp_path / "subtitles.ass",
        total_audio_duration=8.0,
    )

    aligned = [
        AlignedSegment("hook_behavior", "Wild eagle.", 0.0, 4.0),
        AlignedSegment("habitat_life", "Over canopy.", 4.0, 8.0),
    ]
    script = DocumentaryScript(
        title="Test Non-Repeating Eagle",
        description="A wild eagle test. #WildBirds",
        hashtags=["#WildBirds"],
        segments=[ScriptSegment("hook_behavior", "Wild eagle."), ScriptSegment("habitat_life", "Over canopy.")],
        script_model_used="test-model",
        total_words=4,
        video_hook="Silent Apex Hunter",
        thumbnail_hook="Built For The Canopy",
        cta_overlay="Like & Subscribe",
    )
    species = {"id": 999, "common_name": "Pytest Nonrepeat Eagle", "scientific_name": "Aquila testus", "category": "raptor"}

    db = DatabaseManager(tmp_path / "render.db")
    db.initialize()
    renderer = VideoRenderer(db=db, target_resolution=(360, 640), fps=15, encoder_preference=["libx264"])

    # Fake judge: on initial shot_gate flags shot #1 as dirty; on replacement approves it with a distinct hash
    h_distinct_0 = imagehash.hex_to_hash("0000000000000000")
    h_distinct_1 = imagehash.hex_to_hash("ffffffffffffffff")
    h_distinct_repl = imagehash.hex_to_hash("0f0f0f0f0f0f0f0f")

    class _MockVisionJudge:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def audit_rendered_shots(
            self,
            *,
            shot_paths,
            audit_label="shot_gate",
            out_shot_phashes=None,
            **_kwargs,
        ):
            self.calls.append(audit_label)
            if audit_label == "shot_gate":
                if out_shot_phashes is not None:
                    out_shot_phashes[0] = [h_distinct_0, h_distinct_0, h_distinct_0]
                    out_shot_phashes[1] = [h_distinct_1, h_distinct_1, h_distinct_1]
                return {0: (True, ""), 1: (False, "human_face")}
            if out_shot_phashes is not None:
                out_shot_phashes[0] = [h_distinct_repl, h_distinct_repl, h_distinct_repl]
            return {0: (True, "")}

    # Case A: Plenty of unused reserve footage -> replaces shot #1 from fresh reserve cleanly
    dl_rich = [
        DownloadedClipSegment(clip_a, "vidA", "hook_behavior", 9.0, 0.0, 11.5, 0.0, 11.5),
        DownloadedClipSegment(clip_b, "vidB", "habitat_life", 8.8, 0.0, 11.5, 0.0, 11.5),
    ]
    judge_ok = _MockVisionJudge()
    out_dir_to_clean: Path | None = None
    try:
        res = asyncio.run(
            renderer.render_final_short(
                species=species,
                script=script,
                aligned_segments=aligned,
                downloaded_clips=dl_rich,
                master_wav_path=wav_path,
                ass_path=ass_path,
                audio_duration_sec=8.0,
                job_dir=tmp_path / "job_ok",
                clean_score_avg=85.0,
                candidates_used=2,
                source_video_ids=["vidA", "vidB"],
                vision_model_used="test-vision",
                tts_engine_used="test-tts",
                vision_judge=judge_ok,
            )
        )
        out_dir_to_clean = res.output_dir
        assert res.mp4_path.exists()
        assert any(c.startswith("repl_001_") for c in judge_ok.calls)
        meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
        assert meta["technical"]["reserve_replacements_used"] == 1
        assert meta["technical"]["scene_repetition_policy"] == "strict_zero_repeat"
    finally:
        if out_dir_to_clean is not None and out_dir_to_clean.parent == OUTPUT_DIR:
            safe_cleanup(out_dir_to_clean)

    # Verify Stage 2 balanced clip selection spreads long monolithic videos across full timeline & caps at ~180s
    from app.youtube_scout import select_clips_for_download

    long_doc = [
        UsableClip("doc1", "https://youtube.com/watch?v=doc1", 540.0, 5.0, 530.0, "habitat_life", 9.0)
    ]
    picked = select_clips_for_download(long_doc, max_total_sec=180.0)
    assert len(picked) >= 5
    assert 150.0 <= sum(c.duration for c in picked) <= 186.0
    # Must span from early to late in the 540s video (not just first 180s) and never overlap
    assert picked[0].start_sec < 30.0
    assert picked[-1].end_sec > 480.0
    for a, b in zip(picked, picked[1:]):
        assert b.start_sec >= a.end_sec

    # Case B: Zero reserve left (clips exactly 4.05s each for two 4.0s shots) -> MUST abort instead of cloning!
    dl_tight = [
        DownloadedClipSegment(clip_a, "vidA", "hook_behavior", 9.0, 0.0, 4.1, 0.0, 4.1),
        DownloadedClipSegment(clip_b, "vidB", "habitat_life", 8.8, 0.0, 4.1, 0.0, 4.1),
    ]
    with pytest.raises(DirtyFootageRejectedError, match="without repeating"):
        asyncio.run(
            renderer.render_final_short(
                species=species,
                script=script,
                aligned_segments=aligned,
                downloaded_clips=dl_tight,
                master_wav_path=wav_path,
                ass_path=ass_path,
                audio_duration_sec=8.0,
                job_dir=tmp_path / "job_dry",
                clean_score_avg=85.0,
                candidates_used=2,
                source_video_ids=["vidA", "vidB"],
                vision_model_used="test-vision",
                tts_engine_used="test-tts",
                vision_judge=_MockVisionJudge(),
            )
        )


def test_speed_optimizations_stream_picker_1080p_whisper_and_503_cooldown(tmp_path: Path) -> None:
    """Verify fast 1080p H.264 stream selection, 1080x1920 + base.en config, pool order, and 20s 503 cooldown."""
    from app.youtube_scout import pick_best_hd_stream_format

    formats = [
        {"height": 2160, "vcodec": "av01.0.12M", "ext": "mp4", "protocol": "https", "tbr": 22000, "url": "https://cdn/4k.mp4"},
        {"height": 1440, "vcodec": "vp9", "ext": "webm", "protocol": "https", "tbr": 9500, "url": "https://cdn/1440.webm"},
        {"height": 1080, "vcodec": "avc1.640028", "ext": "mp4", "protocol": "https", "tbr": 3800, "url": "https://cdn/1080_h264.mp4", "http_headers": {"User-Agent": "TestUA"}},
        {"height": 1080, "vcodec": "avc1.640028", "ext": "mp4", "protocol": "m3u8_native", "tbr": 4200, "url": "https://cdn/1080.m3u8"},
    ]
    picked = pick_best_hd_stream_format(formats, max_height=1080)
    assert picked == ("https://cdn/1080_h264.mp4", "mp4", "TestUA")

    # Fallback to 1440p webm (.mkv safe container) when no 1080p direct stream exists
    picked_fb = pick_best_hd_stream_format(formats[:2], max_height=1080)
    assert picked_fb == ("https://cdn/1440.webm", "mkv", None)

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["target_resolution"] == [1080, 1920]
    assert cfg["whisper_model"] == "base.en"
    assert cfg["model_pools"]["vision"][0]["id"] == "gemini-3.1-flash-lite"
    assert cfg["model_pools"]["script"][0]["id"] == "gemini-3.6-flash"

    db = DatabaseManager(tmp_path / "studio.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    t0 = time.monotonic()
    qg.record_failure("vision", "gemini-3.5-flash-lite", FakeAPIError(503, "Service unavailable overloaded"))
    st = qg.model_states["gemini-3.5-flash-lite"]
    assert st.status == STATUS_COOLDOWN
    assert st.was_in_cooldown is False
    assert 15.0 <= (st.cooldown_until - t0) <= 22.0

    eng = SubtitleEngine(db=db)
    assert eng.default_model_name == "base.en"


def test_delete_output_removes_db_record_and_disk_folder() -> None:
    """Verify DELETE /api/outputs/{id} removes both render_history record and output subfolder safely."""
    from fastapi.testclient import TestClient

    from app import OUTPUT_DIR
    from app.main import _resolve_safe_output_folder, app, studio

    # Safety check: never allow resolving OUTPUT_DIR itself or any external path
    assert _resolve_safe_output_folder(OUTPUT_DIR / "orphan.mp4") is None
    assert _resolve_safe_output_folder(Path("/tmp/outside/video.mp4")) is None

    test_out_dir = OUTPUT_DIR / "_pytest_delete_output_check"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    fake_mp4 = test_out_dir / "eagle_1080p.mp4"
    fake_cover = test_out_dir / "cover.jpg"
    fake_thumb = test_out_dir / "thumbnail_titled.jpg"
    fake_meta = test_out_dir / "metadata.json"
    fake_mp4.write_bytes(b"mp4data")
    fake_cover.write_bytes(b"jpgdata")
    fake_thumb.write_bytes(b"thumbdata")
    fake_meta.write_text(json.dumps({"title": "Delete Me Eagle"}), encoding="utf-8")

    render_id = None
    try:
        with TestClient(app) as client:
            render_id = studio.db.record_render_history(
                species_id=1,
                mp4_path=fake_mp4,
                metadata_path=fake_meta,
                cover_path=fake_cover,
                duration_sec=60.0,
                clean_score_avg=85.0,
                candidates_used=1,
                vision_model_used="test",
                script_model_used="test",
                tts_engine_used="test",
                encoder_used="libx264",
            )
            assert studio.db.get_render_by_id(render_id) is not None

            resp = client.delete(f"/api/outputs/{render_id}")
            assert resp.status_code == 200
            body = resp.json()
            assert body["ok"] is True
            assert body["deleted_id"] == render_id
            assert body["folder_removed"] is True
            assert not test_out_dir.exists()
            assert studio.db.get_render_by_id(render_id) is None
            assert OUTPUT_DIR.exists()

            # Deleting an already-deleted ID cleanly returns 404
            resp_again = client.delete(f"/api/outputs/{render_id}")
            assert resp_again.status_code == 404
            render_id = None
    finally:
        if render_id is not None:
            studio.db.delete_render_record(render_id)
        if test_out_dir.exists():
            safe_cleanup(test_out_dir)


def test_smart_bird_face_framing_box2d_and_ffmpeg_render(tmp_path: Path) -> None:
    """Verify native box_2d localization, full_bleed pan vs ambient_fit close-up math, and end-to-end render."""
    import subprocess

    import imagehash
    import numpy as np
    import soundfile as sf

    from app import OUTPUT_DIR, resolve_binary
    from app.script_tts_engine import DocumentaryScript
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import VideoRenderer
    from app.vision_judge import (
        BirdFrameBox,
        ShotFramingPlan,
        build_audit_sheet_16x9,
        compute_shot_framing_plan,
        parse_box2d_framing_grid,
    )

    # 1. Verify 4x2 landscape sheet + native box_2d mapping accuracy
    dummy_frames: list[Path] = []
    for i in range(4):
        fp = tmp_path / f"kf_{i}.jpg"
        Image.new("RGB", (320, 180), color=(40 + i * 20, 90, 60)).save(fp, format="JPEG")
        dummy_frames.append(fp)

    sheet_p, cols, rows, tw, th, gap = build_audit_sheet_16x9(dummy_frames, tmp_path / "box_sheet.jpg", (320, 180), 4, 12)
    assert sheet_p.exists() and cols == 4 and rows == 1
    sheet_w = tw * cols + gap * (cols + 1)
    sheet_h = th * rows + gap * (rows + 1)

    def _to_box2d(tile_idx: int, lx0: float, lx1: float, ly0: float, ly1: float) -> list[int]:
        tx0 = gap + tile_idx * (tw + gap)
        ty0 = gap
        return [
            round((ty0 + ly0 * th) / sheet_h * 1000),
            round((tx0 + lx0 * tw) / sheet_w * 1000),
            round((ty0 + ly1 * th) / sheet_h * 1000),
            round((tx0 + lx1 * tw) / sheet_w * 1000),
        ]

    raw_dets = [
        {"label": "bird_head", "box_2d": _to_box2d(0, 0.08, 0.28, 0.15, 0.55)},
        {"label": "bird_body", "box_2d": _to_box2d(0, 0.06, 0.30, 0.15, 0.88)},
        {"label": "bird_head", "box_2d": _to_box2d(1, 0.68, 0.88, 0.18, 0.58)},
        {"label": "bird_head", "box_2d": _to_box2d(2, 0.22, 0.78, 0.10, 0.85)},  # wide close-up!
        {"label": "bird_body", "box_2d": _to_box2d(3, 0.10, 0.90, 0.10, 0.90)},  # NO bird_head (talons/wings)!
    ]
    parsed = parse_box2d_framing_grid(raw_dets, tile_count=4, cols=cols, rows=rows, tile_w=tw, tile_h=th, gap=gap)
    assert len(parsed) == 4
    assert parsed[0].has_bird_face is True and abs(parsed[0].head_x_min - 0.08) < 0.02
    assert parsed[1].has_bird_face is True and abs(parsed[1].head_x_max - 0.88) < 0.02
    assert parsed[2].has_bird_face is True and (parsed[2].head_x_max - parsed[2].head_x_min) > 0.50
    assert parsed[3].has_bird_face is False

    # 2. Verify framing planner selects full_bleed tracking for off-center perched/moving birds,
    #    ambient_fit for wide close-ups, and rejects missing faces
    plan_left = compute_shot_framing_plan(parsed[0], parsed[0])
    assert plan_left.has_bird_face is True
    assert plan_left.mode == "full_bleed"
    assert plan_left.x_center_start < 0.25

    plan_pan = compute_shot_framing_plan(parsed[0], parsed[1])
    assert plan_pan.has_bird_face is True
    assert plan_pan.mode == "full_bleed"
    assert plan_pan.x_center_start < 0.25 and plan_pan.x_center_end > 0.75

    plan_closeup = compute_shot_framing_plan(parsed[2], parsed[2])
    assert plan_closeup.has_bird_face is True
    assert plan_closeup.mode == "ambient_fit"
    assert plan_closeup.crop_w_ratio >= 0.58

    plan_headless = compute_shot_framing_plan(parsed[0], parsed[3])
    assert plan_headless.has_bird_face is False

    # 3. Verify FFmpeg command generation for both VA-API & CPU in full_bleed pan and ambient_fit modes
    vaapi = next(c for c in build_encoder_candidates("/dev/dri/renderD128") if c.codec == "h264_vaapi")
    cmd_pan = build_shot_ffmpeg_cmd(
        encoder=vaapi,
        clip_path=tmp_path / "in.mp4",
        trim_start=0.0,
        duration=4.0,
        loop_input=False,
        width=1080,
        height=1920,
        fps=30,
        output_path=tmp_path / "out_pan.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
        framing=plan_pan,
    )
    assert "-vf" in cmd_pan
    assert "min(1,t/4.000)" in cmd_pan[cmd_pan.index("-vf") + 1]
    assert ",format=nv12,hwupload" in cmd_pan[cmd_pan.index("-vf") + 1]

    cmd_amb = build_shot_ffmpeg_cmd(
        encoder=vaapi,
        clip_path=tmp_path / "in.mp4",
        trim_start=0.0,
        duration=4.0,
        loop_input=False,
        width=1080,
        height=1920,
        fps=30,
        output_path=tmp_path / "out_amb.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
        framing=plan_closeup,
    )
    assert "-filter_complex" in cmd_amb
    fc = cmd_amb[cmd_amb.index("-filter_complex") + 1]
    assert "boxblur=4:2" in fc and "overlay=" in fc and ",format=nv12,hwupload[vout]" in fc
    assert "-map" in cmd_amb and "[vout]" in cmd_amb

    # 4. Real FFmpeg end-to-end render test: Shot #0 uses ambient_fit, Shot #1 lacks face -> pre-swapped from fresh reserve!
    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available")

    clip_a = tmp_path / "src_a_169.mp4"
    clip_b = tmp_path / "src_b_169.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=12", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip_a)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "smptebars=size=640x360:rate=15:duration=12", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip_b)],
        check=True,
        capture_output=True,
    )
    wav_path = tmp_path / "narr_frame.wav"
    sr = 24000
    t = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.1 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")
    ass_path = generate_ass_subtitles(
        [WordTiming("Sharp", 0.2, 1.0), WordTiming("owl", 1.2, 2.0), WordTiming("eyes", 2.2, 3.0)],
        tmp_path / "sub_frame.ass",
        total_audio_duration=8.0,
    )
    aligned = [
        AlignedSegment("hook_behavior", "Sharp owl eyes.", 0.0, 4.0),
        AlignedSegment("habitat_life", "Over snowy pines.", 4.0, 8.0),
    ]
    script = DocumentaryScript(
        title="Test Framed Owl",
        description="A wild owl test. #WildBirds",
        hashtags=["#WildBirds"],
        segments=[ScriptSegment("hook_behavior", "Sharp owl eyes."), ScriptSegment("habitat_life", "Over snowy pines.")],
        script_model_used="test-model",
        total_words=6,
        video_hook="Silent Winter Hunter",
        thumbnail_hook="Uncropped Owl Portrait",
        cta_overlay="Like & Subscribe",
    )
    species = {"id": 998, "common_name": "Pytest Framed Owl", "scientific_name": "Strix testus", "category": "owl"}
    db = DatabaseManager(tmp_path / "frame_render.db")
    db.initialize()
    renderer = VideoRenderer(db=db, target_resolution=(360, 640), fps=15, encoder_preference=["libx264"])

    h0 = imagehash.hex_to_hash("0000000000000000")
    h1 = imagehash.hex_to_hash("ffffffffffffffff")

    class _FramingMockJudge:
        async def analyze_shots_framing(self, *, shots, label="pass1", **_kwargs):
            if label == "pass1":
                return {
                    0: ShotFramingPlan(mode="ambient_fit", crop_w_ratio=0.64, x_center_start=0.5, x_center_end=0.5, has_bird_face=True),
                    1: ShotFramingPlan(has_bird_face=False, reason="bird_face_missing_in_shot"),
                }
            # Pre-swap reserve candidate has a clear bird face on left third -> full_bleed tracked
            return {0: ShotFramingPlan(mode="full_bleed", crop_w_ratio=0.3164, x_center_start=0.22, x_center_end=0.35, has_bird_face=True)}

        async def audit_rendered_shots(self, *, shot_paths, out_shot_phashes=None, **_kwargs):
            if out_shot_phashes is not None:
                out_shot_phashes[0] = [h0, h0, h0]
                if len(shot_paths) > 1:
                    out_shot_phashes[1] = [h1, h1, h1]
            return {i: (True, "") for i in range(len(shot_paths))}

    dl_clips = [
        DownloadedClipSegment(clip_a, "vidA", "hook_behavior", 9.0, 0.0, 11.5, 0.0, 11.5),
        DownloadedClipSegment(clip_b, "vidB", "habitat_life", 8.8, 0.0, 11.5, 0.0, 11.5),
    ]
    out_dir_to_clean: Path | None = None
    try:
        res = asyncio.run(
            renderer.render_final_short(
                species=species,
                script=script,
                aligned_segments=aligned,
                downloaded_clips=dl_clips,
                master_wav_path=wav_path,
                ass_path=ass_path,
                audio_duration_sec=8.0,
                job_dir=tmp_path / "job_frame",
                clean_score_avg=90.0,
                candidates_used=2,
                source_video_ids=["vidA", "vidB"],
                vision_model_used="test-vision",
                tts_engine_used="test-tts",
                vision_judge=_FramingMockJudge(),
            )
        )
        out_dir_to_clean = res.output_dir
        assert res.mp4_path.exists()
        meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
        assert meta["technical"]["framing_policy"] == "smart_bird_face_no_crop"
        assert meta["technical"]["ambient_fit_shots_count"] == 1
        assert meta["technical"]["full_bleed_shots_count"] == 1
        assert meta["technical"]["headless_shots_swapped"] == 1
    finally:
        if out_dir_to_clean is not None and out_dir_to_clean.parent == OUTPUT_DIR:
            safe_cleanup(out_dir_to_clean)


def test_parse_tile_audit_payload_handles_dict_and_list_formats() -> None:
    """Verify parse_tile_audit_payload handles gemini-3.5-flash-lite dict-keyed tiles as well as lists."""
    # 1. Dict keyed inside "tiles" (exact format emitted by gemini-3.5-flash-lite)
    dict_payload = {
        "tiles": {
            "1": {
                "clean": True,
                "has_human": False,
                "has_text_or_graphic": False,
                "has_bird": True,
                "has_bird_face": True,
                "face_cropped": False,
                "reason": "",
            },
            "2": {
                "clean": False,
                "has_human": False,
                "has_text_or_graphic": True,
                "has_bird": True,
                "has_bird_face": True,
                "face_cropped": False,
                "reason": "corner watermark",
            },
            "Tile 3": {
                "clean": True,
                "has_human": False,
                "has_text_or_graphic": False,
                "has_bird": True,
                "has_bird_face": True,
                "face_cropped": False,
                "reason": "",
            },
        }
    }
    verdicts = VisionJudge.parse_tile_audit_payload(dict_payload, 3)
    assert len(verdicts) == 3
    assert verdicts[0].clean is True
    assert verdicts[1].clean is False and verdicts[1].has_text_or_graphic is True
    assert verdicts[2].clean is True

    # 2. Top-level dict without "tiles" wrapper
    top_dict = {
        "1": {
            "clean": True,
            "has_human": False,
            "has_text_or_graphic": False,
            "has_bird": True,
            "has_bird_face": True,
            "face_cropped": False,
        }
    }
    v_top = VisionJudge.parse_tile_audit_payload(top_dict, 2)
    assert v_top[0].clean is True
    assert v_top[1].clean is False and v_top[1].reason == "unverified_missing_tile"


def test_youtube_scout_distinguishes_network_outage_vs_antibot_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DNS/network failures raise NetworkUnavailableError and real anti-bot raises YouTubeBotBlockedError."""
    from app.youtube_scout import (
        NetworkUnavailableError,
        YouTubeBotBlockedError,
        is_network_error_text,
        is_youtube_bot_error_text,
    )

    assert is_network_error_text("Failed to resolve 'www.youtube.com' ([Errno -3] Temporary failure in name resolution)")
    assert is_youtube_bot_error_text("ERROR: [youtube] abc: Sign in to confirm you're not a bot.")
    assert not is_youtube_bot_error_text("Anti-bot pacing jitter (1.4s)")

    db = DatabaseManager(tmp_path / "net_guard.db")
    db.initialize()
    scout = YouTubeScout(db=db)

    async def _fake_dns_fail(*_args, **_kwargs):
        return 1, "", "ERROR: Unable to download API page: Failed to resolve 'www.youtube.com'"

    monkeypatch.setattr("app.youtube_scout.run_tracked_subprocess", _fake_dns_fail)
    with pytest.raises(NetworkUnavailableError):
        asyncio.run(scout._search_flat_metadata("Bald Eagle wildlife 4k"))

    async def _fake_bot_fail(*_args, **_kwargs):
        return 1, "", "ERROR: [youtube] xyz12345678: Sign in to confirm you're not a bot."

    monkeypatch.setattr("app.youtube_scout.run_tracked_subprocess", _fake_bot_fail)
    with pytest.raises(YouTubeBotBlockedError):
        asyncio.run(scout._search_flat_metadata("Bald Eagle wildlife 4k"))


def test_ambient_fit_caps_width_to_slice_off_corner_watermarks() -> None:
    """Verify normal ambient_fit stays <= 0.68 wide to exclude outer 16% YouTube corner logos."""
    from app.vision_judge import BirdFrameBox, compute_shot_framing_plan

    # Wide body spanning 0.14..0.90 (like Great Hornbill with corner subscribe button at x=0.91..1.00)
    box = BirdFrameBox(
        has_bird_face=True,
        head_x_min=0.33,
        head_x_max=0.55,
        head_y_min=0.15,
        head_y_max=0.33,
        body_x_min=0.33,
        body_x_max=0.91,
        body_y_min=0.15,
        body_y_max=0.52,
    )
    plan = compute_shot_framing_plan(box, box)
    assert plan.has_bird_face is True
    assert plan.mode == "ambient_fit"
    assert plan.crop_w_ratio <= 0.68
    # Verify outer-right corner [0.91, 1.00] is strictly outside the rendered window
    right_edge = plan.x_center_start + (plan.crop_w_ratio / 2.0)
    assert right_edge <= 0.845


def test_framing_safe_zone_full_bleed_preference_and_single_keyframe_anchor() -> None:
    """Verify safe-zone clamping slices off left/right 16% corner watermarks, keeps medium birds full_bleed, and supports single-keyframe anchoring."""
    from app.vision_judge import (
        VISION_AUDIT_MAX_TOKENS,
        VISION_CONTACT_MAX_TOKENS,
        VISION_FRAMING_MAX_TOKENS,
        BirdFrameBox,
        compute_shot_framing_plan,
    )

    # 1. Medium perched bird (body width 0.36 <= 0.46, head inside [0.16, 0.84]) -> stays fast full_bleed & avoids left 16% watermark
    perched = BirdFrameBox(
        has_bird_face=True,
        head_x_min=0.22,
        head_x_max=0.36,
        head_y_min=0.18,
        head_y_max=0.40,
        body_x_min=0.12,
        body_x_max=0.46,
        body_y_min=0.18,
        body_y_max=0.82,
    )
    plan_fb = compute_shot_framing_plan(perched, perched)
    assert plan_fb.has_bird_face is True
    assert plan_fb.mode == "full_bleed"
    left_edge = plan_fb.x_center_start - (plan_fb.crop_w_ratio / 2.0)
    assert left_edge >= 0.155  # outer left 16% watermark sliced cleanly off
    assert left_edge <= perched.head_x_min  # bird head fully inside

    # 2. Wide bird on left side (ambient_fit) -> window clamped inside [0.16, 0.84]
    wide_left = BirdFrameBox(
        has_bird_face=True,
        head_x_min=0.26,
        head_x_max=0.46,
        head_y_min=0.15,
        head_y_max=0.45,
        body_x_min=0.10,
        body_x_max=0.65,
        body_y_min=0.15,
        body_y_max=0.80,
    )
    plan_wl = compute_shot_framing_plan(wide_left, wide_left)
    assert plan_wl.mode == "ambient_fit"
    assert plan_wl.x_center_start - (plan_wl.crop_w_ratio / 2.0) >= 0.155
    assert plan_wl.x_center_start + (plan_wl.crop_w_ratio / 2.0) <= 0.845

    # 3. Single-keyframe anchor recovers missed detection on 1 of 2 keyframes, but still rejects head_cut_in_source or both missing
    missed = BirdFrameBox(has_bird_face=False)
    sliced = BirdFrameBox(has_bird_face=False, head_cut_in_source=True)
    assert compute_shot_framing_plan(perched, missed, allow_single_keyframe_anchor=True).has_bird_face is True
    assert compute_shot_framing_plan(perched, sliced, allow_single_keyframe_anchor=True).has_bird_face is False
    assert compute_shot_framing_plan(missed, missed, allow_single_keyframe_anchor=True).has_bird_face is False

    # 4. Hard output token caps prevent runaway 15,000+ token loops
    assert 512 <= VISION_FRAMING_MAX_TOKENS <= 1200
    assert 1024 <= VISION_AUDIT_MAX_TOKENS <= 2048
    assert 1024 <= VISION_CONTACT_MAX_TOKENS <= 2048


def test_tts_gentle_duration_fit_prevents_footage_reserve_exhaustion(tmp_path: Path) -> None:
    """Verify fit_narration_duration gently speeds up oversized TTS WAV so unique footage reserve is preserved."""
    import numpy as np
    import soundfile as sf

    from app import resolve_binary
    from app.script_tts_engine import (
        SCRIPT_MAX_OUTPUT_TOKENS,
        SCRIPT_THINKING_BUDGET,
        NarrationResult,
        ScriptTTSEngine,
    )

    assert SCRIPT_MAX_OUTPUT_TOKENS <= 2500
    assert SCRIPT_THINKING_BUDGET <= 1024

    if not resolve_binary("ffmpeg"):
        pytest.skip("ffmpeg not available")

    db = DatabaseManager(tmp_path / "fit_tts.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    eng = ScriptTTSEngine(db=db, quota_guard=qg)

    sr = 48000
    orig_dur = 48.0
    t = np.linspace(0.0, orig_dur, int(sr * orig_dur), endpoint=False, dtype=np.float32)
    wav_path = tmp_path / "narration_master.wav"
    sf.write(str(wav_path), 0.12 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")

    narr = NarrationResult(
        raw_wav_path=wav_path,
        master_wav_path=wav_path,
        tts_engine_used="test-tts",
        duration_sec=orig_dur,
    )
    fitted = asyncio.run(eng.fit_narration_duration(narr, max_duration_sec=42.0))
    assert fitted.duration_sec <= 42.6
    assert fitted.duration_sec >= 40.5


def test_worker_multi_video_topup_and_render_rescue_same_species(tmp_path: Path) -> None:
    """Verify worker keeps clean clips when video #1 falls short (<70s), tops up with video #2 of SAME species, and rescues render without re-paying Script/TTS."""
    from types import SimpleNamespace

    from app.script_tts_engine import DocumentaryScript, NarrationResult
    from app.subtitle_engine import AlignedSegment, SubtitleBuildResult
    from app.video_renderer import DirtyFootageRejectedError, RenderOutput
    from app.vision_judge import AccumulationResult, EvaluatedCandidate, UsableClip
    from app.worker import StudioWorker

    db = DatabaseManager(tmp_path / "topup_worker.db")
    db.initialize()
    db.add_species_batch([("Peregrine Falcon", "Falco peregrinus", "raptor")])
    species = db.claim_next_species(["raptor"])
    assert species is not None
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)

    # 1. Verify target_clean_duration_override allows lean top-up pass in Stage 1
    topup_cand = EvaluatedCandidate(
        index=1,
        video_id="vid_topup",
        video_url="https://youtube.com/watch?v=vid_topup",
        title="Peregrine Falcon Topup",
        duration_sec=200.0,
        grid_path=tmp_path / "g.jpg",
        grid_web_url="/temp/g.jpg",
        clean_percentage=72.0,
        usable_seconds=42.0,
        reject_reasons=[],
        usable_clips=[UsableClip("vid_topup", "u", 200.0, 10.0, 52.0, "habitat_life", 8.5)],
        verdict="rejected",
        vision_model_used="test-vision",
    )
    assert judge.evaluate_accumulation([topup_cand]).passed is False
    assert judge.evaluate_accumulation([topup_cand], target_clean_duration_override=35.0).passed is True
    assert len(YouTubeScout.build_queries(species, include_extended=True)) == 5

    # 2. End-to-end StudioWorker._process_single_species multi-round top-up + render rescue
    scout_calls: list[dict[str, Any]] = []
    script_calls = 0
    tts_calls = 0
    render_calls = 0

    def _make_cand(vid: str, sec: float) -> EvaluatedCandidate:
        return EvaluatedCandidate(
            index=1,
            video_id=vid,
            video_url=f"https://youtube.com/watch?v={vid}",
            title=f"Peregrine Falcon {vid}",
            duration_sec=240.0,
            grid_path=tmp_path / f"{vid}.jpg",
            grid_web_url=f"/temp/{vid}.jpg",
            clean_percentage=75.0,
            usable_seconds=sec,
            reject_reasons=[],
            usable_clips=[UsableClip(vid, f"https://youtube.com/watch?v={vid}", 240.0, 0.0, sec, "habitat_life", 8.8)],
            verdict="approved",
            vision_model_used="test-vision",
            accepted=True,
        )

    class _MockScout:
        async def scout_and_judge_species(
            self,
            *,
            exclude_video_ids=None,
            include_extended_queries=False,
            target_clean_sec_override=None,
            **_kwargs,
        ):
            excluded = set(exclude_video_ids or ())
            scout_calls.append(
                {
                    "excluded": excluded,
                    "extended": include_extended_queries,
                    "target_override": target_clean_sec_override,
                }
            )
            vid = f"falcon_v{len(scout_calls)}"
            assert vid not in excluded
            cand = _make_cand(vid, 120.0 if len(scout_calls) == 1 else 45.0)
            return AccumulationResult(
                passed=True,
                weighted_clean_percent=75.0,
                total_usable_seconds=cand.usable_seconds,
                accepted_candidates=[cand],
                all_evaluated=[cand],
                vision_models_used=["test-vision"],
                summary_reason="ok",
            )

        async def download_approved_sections(self, clips, job_dir, **_kwargs):
            vid = clips[0].video_id
            # Round 1 yields 52.0s (<60s!), Round 2 adds +30s (total 82.0s!), Round 3 (render rescue) adds +35s!
            dur = 52.0 if vid == "falcon_v1" else (30.0 if vid == "falcon_v2" else 35.0)
            f = Path(job_dir) / f"{vid}.mp4"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"fake")
            return [DownloadedClipSegment(f, vid, "habitat_life", 8.8, 0.0, dur, 0.0, dur)]

    async def _fake_scrub(*, downloaded_clips, **_kwargs):
        return list(downloaded_clips)

    judge.scrub_downloaded_clips = _fake_scrub  # type: ignore[method-assign]

    class _MockScriptTTS:
        async def generate_script(self, *_args, **_kwargs):
            nonlocal script_calls
            script_calls += 1
            return DocumentaryScript(
                title="Peregrine Falcon Mystery",
                description="Fastest raptor on earth. #PeregrineFalcon",
                hashtags=["#PeregrineFalcon"],
                segments=[ScriptSegment(tag, f"Line for {tag}.") for tag in ACTION_TAGS],
                script_model_used="test-script",
                total_words=110,
            )

        async def synthesize_master_narration(self, *, job_dir, **_kwargs):
            nonlocal tts_calls
            tts_calls += 1
            wav = Path(job_dir) / "narration_master.wav"
            wav.write_bytes(b"RIFF")
            return NarrationResult(wav, wav, "test-tts", 60.0)

    class _MockSubtitle:
        async def transcribe_and_align(self, *, output_ass_path, **_kwargs):
            Path(output_ass_path).write_text("[Script Info]\n", encoding="utf-8")
            segs = [AlignedSegment(tag, "text", i * 10.0, (i + 1) * 10.0) for i, tag in enumerate(ACTION_TAGS)]
            return SubtitleBuildResult(Path(output_ass_path), segs, [], "cpu", 60.0)

    class _MockRenderer:
        width = 1080
        height = 1920
        encoder = SimpleNamespace(badge="TEST", codec="libx264")

        async def render_final_short(self, *, downloaded_clips, job_dir, source_video_ids, **_kwargs):
            nonlocal render_calls
            render_calls += 1
            if render_calls == 1:
                assert set(source_video_ids) == {"falcon_v1", "falcon_v2"}
                raise DirtyFootageRejectedError("shot #8 dirty; reserve exhausted")
            # Attempt #2 must include fresh falcon_v3 prioritized ahead of v1/v2!
            assert downloaded_clips[0].video_id == "falcon_v3"
            assert set(source_video_ids) == {"falcon_v3", "falcon_v1", "falcon_v2"}
            out_dir = tmp_path / "out_falcon"
            out_dir.mkdir(exist_ok=True)
            mp4 = out_dir / "peregrine_falcon_1080p.mp4"
            cov = out_dir / "cover.jpg"
            meta = out_dir / "metadata.json"
            for p in (mp4, cov, meta):
                p.write_bytes(b"ok")
            return RenderOutput(out_dir, mp4, cov, cov, out_dir / "caption.txt", meta, 60.0, "libx264")

    worker = StudioWorker(
        db=db,
        quota_guard=qg,
        species_manager=SpeciesManager(db, qg),
        youtube_scout=_MockScout(),  # type: ignore[arg-type]
        vision_judge=judge,
        script_tts_engine=_MockScriptTTS(),  # type: ignore[arg-type]
        subtitle_engine=_MockSubtitle(),  # type: ignore[arg-type]
        video_renderer=_MockRenderer(),  # type: ignore[arg-type]
    )
    asyncio.run(worker._process_single_species(species))

    assert len(scout_calls) == 3
    assert scout_calls[1]["excluded"] == {"falcon_v1"} and scout_calls[1]["extended"] is True
    assert scout_calls[2]["excluded"] == {"falcon_v1", "falcon_v2"} and scout_calls[2]["extended"] is True
    # Script and TTS paid ONLY ONCE even after render rescue!
    assert script_calls == 1
    assert tts_calls == 1
    assert render_calls == 2
    conn = db._connect()
    try:
        row = conn.execute("SELECT status FROM species WHERE id = ?", (species["id"],)).fetchone()
        assert row["status"] == "completed"
    finally:
        conn.close()


def test_strict_anti_ai_video_metadata_and_vision_gates() -> None:
    """Verify AI-generated / CGI / synthetic videos are strictly rejected at title, metadata, Stage 1, and Stage 2 gates without false-blocking real wildlife."""
    from app.vision_judge import sanitize_vision_payload
    from app.youtube_scout import detect_ai_metadata_signal

    # 1. Title & AI-slop farm pattern rejections
    ai_titles = [
        "Golden Pheasant 4K AI Documentary",
        "Amazing Wild Birds Made With AI (Sora)",
        "Mute Swan: 199 Days From Egg To Survivor",
        "Snowy Owl 110 Days From Egg to First Flight! | Wild Bird Life Cycle",
        "From Egg to Wild 100 Days of the Red Junglefowl Ancestor",
        "130 Days of Growth: Red crowned Crane From Egg To Survival",
        "Blue-Footed Booby Life Cycle: From Egg to Adult",
        "Hyperrealistic 3D Animation Eagle Flight CGI",
    ]
    for title in ai_titles:
        assert YouTubeScout.is_title_allowed(title) is False, f"Expected AI title blocked: {title}"

    # 2. Authentic real wildlife titles (including words containing 'ai' like rainforest/fairywren/mountain/tail) MUST pass
    real_titles = [
        "The Remarkable Recovery of Hokkaido's Red-Crowned Cranes | 4K UHD | BBC Earth",
        "Superb Fairywren 4K - Iconic Australian Birds",
        "Splendid Fairywrens at Lake Joondalup",
        "Harpy Eagle Wild Behavior in Amazon Rainforest Mountain Canopy 4K",
        "The Bowerbird's Grand Performance! | Life Story | BBC Earth",
        "Gannet life in Newfoundland, Canada",
    ]
    for title in real_titles:
        assert YouTubeScout.is_title_allowed(title) is True, f"False positive on real title: {title}"

    # 3. Full metadata AI disclosure checks (description, tags, channel, YouTube synthetic flag)
    assert detect_ai_metadata_signal({"title": "Wild Owl 4K", "altered_or_synthetic_content": True}) is not None
    assert (
        detect_ai_metadata_signal(
            {
                "title": "Wild Owl 4K",
                "description": "Visuals created with Google Veo 3 and Kling AI.",
                "tags": ["owl", "nature"],
                "channel": "Nature Explorer",
            }
        )
        is not None
    )
    assert (
        detect_ai_metadata_signal(
            {
                "title": "Wild Owl 4K",
                "description": "Altered or synthetic content: sound or visuals were significantly edited or digitally generated.",
            }
        )
        is not None
    )
    assert (
        detect_ai_metadata_signal(
            {
                "title": "Wild Owl 4K",
                "channel": "Survival Nest TV",
                "description": "Relaxing owl documentary.",
            }
        )
        is not None
    )
    assert (
        detect_ai_metadata_signal(
            {
                "title": "Wild Owl 4K",
                "channel": "BBC Earth",
                "description": "Filmed in Hokkaido over three winters on RED camera.",
                "tags": ["bbc earth", "snowy owl", "wildlife"],
            }
        )
        is None
    )

    # 4. Stage 1 fail-closed sanitize_vision_payload forces 0% & [] whenever is_ai_generated is true
    pct, reasons, clips = sanitize_vision_payload(
        {
            "is_ai_generated": True,
            "clean_percentage": 96.0,
            "reject_reasons": [],
            "usable_clips": [{"start_sec": 10.0, "end_sec": 60.0, "action_tag": "habitat_life", "visual_quality_score": 9.5}],
        },
        video_id="ai_vid_1",
        video_url="https://youtube.com/watch?v=ai_vid_1",
        video_duration=200.0,
    )
    assert pct == 0.0
    assert clips == []
    assert any("ai_generated" in r for r in reasons)

    # 5. Stage 2 & Final Shot Gate parse_tile_audit_payload rejects is_ai_or_cgi=True even if clean=True
    verdicts = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {
                    "tile": 1,
                    "clean": True,
                    "is_ai_or_cgi": True,
                    "has_human": False,
                    "has_text_or_graphic": False,
                    "has_bird": True,
                    "has_bird_face": True,
                    "face_cropped": False,
                    "reason": "",
                },
                {
                    "tile": 2,
                    "clean": True,
                    "is_ai_or_cgi": False,
                    "has_human": False,
                    "has_text_or_graphic": False,
                    "has_bird": True,
                    "has_bird_face": True,
                    "face_cropped": False,
                    "reason": "",
                },
            ]
        },
        2,
    )
    assert verdicts[0].clean is False and verdicts[0].is_ai_or_cgi is True and "ai_or_cgi" in verdicts[0].reason
    assert verdicts[1].clean is True and verdicts[1].is_ai_or_cgi is False


def test_generate_json_with_budget_uses_minimal_level_and_recovers_from_generic_400() -> None:
    """Verify thinking_budget=0 maps to thinking_level=MINIMAL (gemini-3.5-flash-lite safe) and retries without thinking_config on generic 400 INVALID_ARGUMENT."""
    from types import SimpleNamespace

    from app.vision_judge import _generate_json_with_budget

    seen_configs: list[Any] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            seen_configs.append(config)
            if len(seen_configs) == 1:
                raise RuntimeError("400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'Request contains an invalid argument.'}}")
            return SimpleNamespace(text='{"ok": true}')

    fake_client = SimpleNamespace(models=_FakeModels())
    resp = _generate_json_with_budget(
        fake_client,  # type: ignore[arg-type]
        model_id="gemini-3.5-flash-lite",
        contents="test",
        temperature=0.0,
        max_output_tokens=1536,
        thinking_budget=0,
    )
    assert resp.text == '{"ok": true}'
    assert len(seen_configs) == 2
    assert seen_configs[0].thinking_config is not None
    assert str(seen_configs[0].thinking_config.thinking_level).upper().endswith("MINIMAL")
    assert seen_configs[1].thinking_config is None
    assert seen_configs[1].max_output_tokens == 1536


def test_action_complete_scene_cut_snapping_and_mid_action_extension(tmp_path: Path) -> None:
    """Verify action shots hold unbroken up to 9s, snap to real camera cuts, and auto-extend when cut mid-action."""
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import (
        plan_visual_shots_with_reserve,
        try_extend_mid_action_shot,
    )

    f1 = tmp_path / "eagle_dive.mp4"
    f2 = tmp_path / "eagle_soar.mp4"
    f1.write_bytes(b"0")
    f2.write_bytes(b"0")

    # 1. An 8.6s foraging_ecology segment with scene_cuts_by_file stays ONE unbroken 8.6s hunting shot (not chopped at 4.3s!)
    clips_hold = [
        DownloadedClipSegment(f1, "vid1", "foraging_ecology", 9.0, 0.0, 16.0, 0.0, 16.0),
        DownloadedClipSegment(f2, "vid2", "habitat_life", 8.5, 0.0, 14.0, 0.0, 14.0),
    ]
    segs_hold = [
        AlignedSegment("foraging_ecology", "Eagle dives and lifts the fish cleanly from icy water.", 0.0, 8.6),
        AlignedSegment("habitat_life", "Across the frozen sea coast.", 8.6, 15.6),
    ]
    planned_hold, _ = plan_visual_shots_with_reserve(
        segs_hold, clips_hold, scene_cuts_by_file={str(f1): [], str(f2): []}
    )
    foraging_shots = [p for p in planned_hold if p.action_tag == "foraging_ecology"]
    assert len(foraging_shots) == 1
    assert abs(foraging_shots[0].duration - 8.6) < 0.01

    # 2. On a 12.0s foraging_ecology segment where real documentary cut is at 7.4s (after fish lift), snap Shot #1 to ~7.32s!
    segs_snap = [AlignedSegment("foraging_ecology", "Full dive splash and fish lift.", 0.0, 12.0)]
    planned_snap, _ = plan_visual_shots_with_reserve(
        segs_snap,
        clips_hold,
        scene_cuts_by_file={str(f1): [7.4], str(f2): []},
    )
    assert len(planned_snap) == 2
    assert abs(planned_snap[0].duration - 7.32) < 0.05
    assert abs(sum(p.duration for p in planned_snap) - 12.0) < 0.01

    # 3. Mid-action extension extends Shot #0 into its unused continuous reserve tail up to camera cut (7.8s), rebalancing Shot #1 cleanly!
    segs_ext = [
        AlignedSegment("habitat_life", "Shot A.", 0.0, 4.5),
        AlignedSegment("closing_shot", "Shot B.", 4.5, 10.5),
    ]
    clips_ext = [
        DownloadedClipSegment(f1, "vid1", "habitat_life", 9.0, 0.0, 14.0, 0.0, 14.0),
        DownloadedClipSegment(f2, "vid2", "closing_shot", 8.5, 0.0, 12.0, 0.0, 12.0),
    ]
    p_ext, res_ext = plan_visual_shots_with_reserve(segs_ext, clips_ext)
    orig_total = sum(p.duration for p in p_ext)
    info = try_extend_mid_action_shot(
        p_ext,
        res_ext,
        0,
        scene_cuts_by_file={str(f1): [7.8]},
    )
    assert info is not None
    assert info["absorbed"] is False
    assert abs(p_ext[0].duration - 7.72) < 0.05
    assert abs(sum(p.duration for p in p_ext) - orig_total) < 0.01
    # Verify remaining reserve on f1 starts strictly AFTER extended shot + gap (0% overlap!)
    f1_res = [r for r in res_ext if r.file_path == f1]
    assert f1_res and f1_res[0].local_start_sec >= (p_ext[0].trim_start + p_ext[0].duration + 0.10)

    # 4. Verify parse_tile_audit_payload captures cut_mid_action=True while keeping clean=True
    verdicts = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {
                    "tile": 1,
                    "clean": True,
                    "is_ai_or_cgi": False,
                    "has_human": False,
                    "has_text_or_graphic": False,
                    "has_bird": True,
                    "has_bird_face": True,
                    "face_cropped": False,
                    "cut_mid_action": True,
                    "reason": "talons entering water mid-catch",
                }
            ]
        },
        1,
    )
    assert verdicts[0].clean is True
    assert verdicts[0].cut_mid_action is True


def test_static_photo_and_ken_burns_slideshow_rejection(tmp_path: Path) -> None:
    """Verify title slideshow filters, frozen still-photo & Ken Burns pan/zoom rejection, and real-motion preservation."""
    import numpy as np
    from PIL import Image, ImageDraw

    from app.vision_judge import (
        detect_stage1_static_slideshow,
        detect_static_frames_in_sequence,
        is_frame_pair_static_or_ken_burns,
        is_rendered_shot_static,
    )

    # 1. Title filter blocks slideshow/photo/wallpaper titles without false-blocking real wildlife documentaries
    assert YouTubeScout.is_title_allowed("Snowy Owl Photo Slideshow 4K") is False
    assert YouTubeScout.is_title_allowed("Beautiful Eagle Pictures of North America") is False
    assert YouTubeScout.is_title_allowed("Kingfisher Wallpapers & Still Photos") is False
    assert YouTubeScout.is_title_allowed("Owl Ken Burns Photo Gallery") is False
    assert YouTubeScout.is_title_allowed("Harpy Eagle Audio Only Nature Ambience") is False
    assert YouTubeScout.is_title_allowed("Peregrine Falcon Flying in Arctic Tundra 4K Wildlife") is True
    assert YouTubeScout.is_title_allowed("Kingfisher Diving Into River Wild Nature") is True

    # 2. Build a textured natural-style 480x480 canvas (foliage + branches + bird)
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:480, 0:480].astype(np.float32)
    bg = (
        115.0
        + 38.0 * np.sin(xx * 0.045) * np.cos(yy * 0.038)
        + 24.0 * np.sin((xx + yy) * 0.085)
        + 16.0 * np.cos((xx - 1.3 * yy) * 0.14)
    )
    canvas = Image.fromarray(np.clip(bg, 20, 235).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(canvas)
    # Branch & wild bird shape near center
    draw.line([(40, 320), (440, 285)], fill=(70, 52, 35), width=14)
    draw.ellipse([(185, 195), (295, 305)], fill=(42, 48, 56), outline=(220, 210, 195), width=4)
    draw.ellipse([(215, 150), (275, 210)], fill=(235, 232, 225), outline=(35, 35, 35), width=3)
    draw.polygon([(272, 174), (308, 184), (272, 194)], fill=(240, 190, 40))

    def _save_noisy(im: Image.Image, name: str, sigma: float = 1.0) -> Path:
        arr = np.asarray(im, dtype=np.float32) + rng.normal(0.0, sigma, (im.height, im.width, 3))
        out = tmp_path / name
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out, format="JPEG", quality=90)
        return out

    base = canvas.crop((60, 60, 420, 420))  # 360x360
    p_base = _save_noisy(base, "base.jpg", sigma=0.0)
    p_frozen = _save_noisy(base, "frozen.jpg", sigma=1.1)
    p_pan = _save_noisy(canvas.crop((84, 60, 444, 420)), "ken_burns_pan.jpg", sigma=1.0)
    p_zoom = _save_noisy(
        canvas.crop((72, 72, 408, 408)).resize((360, 360), Image.Resampling.BICUBIC),
        "ken_burns_zoom.jpg",
        sigma=1.0,
    )
    p_panzoom = _save_noisy(
        canvas.crop((80, 68, 412, 400)).resize((360, 360), Image.Resampling.BICUBIC),
        "ken_burns_panzoom.jpg",
        sigma=1.0,
    )

    # Genuine moving wildlife on tripod: background stays still, bird moves head/wings!
    moving_im = base.copy()
    mdraw = ImageDraw.Draw(moving_im)
    mdraw.ellipse([(140, 110), (235, 215)], fill=(245, 240, 230), outline=(25, 25, 25), width=4)
    mdraw.polygon([(115, 148), (150, 138), (150, 162)], fill=(240, 185, 35))
    mdraw.ellipse([(210, 190), (315, 285)], fill=(25, 30, 38), outline=(235, 235, 235), width=4)
    p_moving_1 = _save_noisy(moving_im, "moving_1.jpg", sigma=0.8)

    moving_im2 = base.copy()
    mdraw2 = ImageDraw.Draw(moving_im2)
    mdraw2.ellipse([(190, 90), (290, 195)], fill=(250, 245, 235), outline=(20, 20, 20), width=4)
    mdraw2.polygon([(285, 128), (325, 140), (285, 152)], fill=(245, 190, 40))
    mdraw2.ellipse([(140, 205), (245, 300)], fill=(30, 36, 44), outline=(230, 230, 230), width=4)
    p_moving_2 = _save_noisy(moving_im2, "moving_2.jpg", sigma=0.8)

    # 3. Pairwise frozen & Ken Burns detection
    assert is_frame_pair_static_or_ken_burns(p_base, p_frozen) == (True, "frozen_still_photo")
    assert is_frame_pair_static_or_ken_burns(p_base, p_pan) == (True, "ken_burns_still_photo")
    assert is_frame_pair_static_or_ken_burns(p_base, p_zoom) == (True, "ken_burns_still_photo")
    assert is_frame_pair_static_or_ken_burns(p_base, p_panzoom) == (True, "ken_burns_still_photo")
    assert is_frame_pair_static_or_ken_burns(p_base, p_moving_1) == (False, "")
    assert is_frame_pair_static_or_ken_burns(p_moving_1, p_moving_2) == (False, "")

    # 4. Sequence detection isolates static middle span while keeping genuine moving frames
    seq_reasons, st_pairs, tot_pairs = detect_static_frames_in_sequence(
        [p_moving_1, p_moving_2, p_base, p_pan, p_moving_1]
    )
    assert tot_pairs == 4
    assert st_pairs == 1
    assert set(seq_reasons.keys()) == {2, 3}
    assert seq_reasons[2] == "ken_burns_still_photo"

    # 5. Stage 1 slideshow guard catches frozen/Ken-Burns slideshow video & passes moving documentary
    is_ss, _, _, _ = detect_stage1_static_slideshow([p_base, p_frozen, p_base, p_pan, p_base, p_zoom, p_base, p_frozen])
    assert is_ss is True
    is_ss_real, _, _, _ = detect_stage1_static_slideshow(
        [p_base, p_moving_1, p_moving_2, p_base, p_moving_1, p_moving_2, p_base, p_moving_1]
    )
    assert is_ss_real is False

    # 6. Final Shot Gate rendered shot check rejects frozen/Ken-Burns/half-frozen & passes moving shots
    assert is_rendered_shot_static([p_base, p_frozen, p_base]) == (True, "frozen_still_photo")
    assert is_rendered_shot_static([p_base, p_zoom, p_panzoom])[0] is True
    assert is_rendered_shot_static([p_moving_1, p_base, p_frozen]) == (True, "frozen_still_photo")
    assert is_rendered_shot_static([p_base, p_moving_1, p_moving_2]) == (False, "")

    # 7. audit_frames_zero_tolerance honors pre_rejected_reasons at $0 API cost without needing GEMINI_API_KEY
    db = DatabaseManager(tmp_path / "static_test.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)
    verdicts = asyncio.run(
        judge.audit_frames_zero_tolerance(
            species={"common_name": "Snowy Owl", "scientific_name": "Bubo scandiacus"},
            frame_paths=[p_base, p_frozen],
            work_dir=tmp_path / "audit_out",
            pre_rejected_reasons={0: "frozen_still_photo", 1: "frozen_still_photo"},
        )
    )
    assert len(verdicts) == 2
    assert all((not v.clean) and v.is_static_photo for v in verdicts)


def test_terrestrial_ground_fowl_excluded_from_seed_expansion_and_queue(tmp_path: Path) -> None:
    """Verify terrestrial ground fowl (unggas darat) are excluded from SEED_SPECIES, expansion, title filter, and DB queue."""
    from data.seed_species import (
        SEED_SPECIES,
        VALID_CATEGORIES,
        build_expansion_prompt,
        is_terrestrial_ground_fowl,
        sanitize_species_batch,
    )

    assert "poultry" not in VALID_CATEGORIES
    assert "flightless" not in VALID_CATEGORIES
    assert len(SEED_SPECIES) >= 150
    for common, sci, cat in SEED_SPECIES:
        assert is_terrestrial_ground_fowl(common, sci, cat) is False, f"Unexpected ground fowl in seed: {common}"

    # Positive exclusions (terrestrial ground fowl / poultry / ratites)
    for bad in (
        ("Wild Turkey", "Meleagris gallopavo", "poultry"),
        ("Red Junglefowl", "Gallus gallus", "poultry"),
        ("Helmeted Guineafowl", "Numida meleagris", "poultry"),
        ("Common Ostrich", "Struthio camelus", "flightless"),
        ("Southern Cassowary", "Casuarius casuarius", "flightless"),
        ("North Island Brown Kiwi", "Apteryx mantelli", "flightless"),
        ("South Island Takahe", "Porphyrio hochstetteri", "flightless"),
        ("Kakapo", "Strigops habroptilus", "parrot"),
        ("Southern Ground Hornbill", "Bucorvus leadbeateri", "exotic"),
        ("Golden Pheasant", "Chrysolophus pictus", "poultry"),
    ):
        assert is_terrestrial_ground_fowl(*bad) is True

    # Authentic wild birds (flying, singing, nesting, marine) MUST pass
    for good in (
        ("Common Nightingale", "Luscinia megarhynchos", "songbird"),
        ("Baya Weaver", "Ploceus philippinus", "songbird"),
        ("Common Kingfisher", "Alcedo atthis", "exotic"),
        ("Harpy Eagle", "Harpia harpyja", "raptor"),
        ("Emperor Penguin", "Aptenodytes forsteri", "seabird"),
        ("Mandarin Duck", "Aix galericulata", "waterfowl"),
        ("Eurasian Wren", "Troglodytes troglodytes", "songbird"),
        ("Great Hornbill", "Buceros bicornis", "exotic"),
    ):
        assert is_terrestrial_ground_fowl(*good) is False

    # Expansion sanitizer strips terrestrial ground fowl automatically
    sanitized = sanitize_species_batch(
        [
            {"common_name": "Wild Turkey", "scientific_name": "Meleagris gallopavo", "category": "poultry"},
            {"common_name": "Common Ostrich", "scientific_name": "Struthio camelus", "category": "flightless"},
            {"common_name": "Azure Kingfisher", "scientific_name": "Ceyx azureus", "category": "exotic"},
            {"common_name": "Wood Thrush", "scientific_name": "Hylocichla mustelina", "category": "songbird"},
        ]
    )
    assert [r[0] for r in sanitized] == ["Azure Kingfisher", "Wood Thrush"]
    exp_prompt = build_expansion_prompt(["Harpy Eagle"])
    assert "STRICTLY EXCLUDE" in exp_prompt and "ostriches" in exp_prompt.lower()

    # Legacy DB migration excludes pending ground fowl and migrates pending marine penguins to seabird
    db = DatabaseManager(tmp_path / "legacy.db")
    db.initialize()
    db.add_species_batch(
        [
            ("Wild Turkey", "Meleagris gallopavo", "poultry"),
            ("Common Ostrich", "Struthio camelus", "flightless"),
            ("South Island Takahe", "Porphyrio hochstetteri", "flightless"),
            ("Adelie Penguin", "Pygoscelis adeliae", "flightless"),
        ]
    )
    stats = db.sync_true_bird_species_pool()
    assert stats["excluded_fowl"] == 3
    assert stats["migrated_marine"] == 1
    assert stats["added_wild_birds"] >= 150

    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    sm = SpeciesManager(db=db, quota_guard=qg)
    for _ in range(12):
        picked = sm.pick_next_species()
        assert picked is not None
        assert is_terrestrial_ground_fowl(picked["common_name"], picked["scientific_name"], picked["category"]) is False
        db.mark_species_completed(picked["id"], tmp_path / f"done_{picked['id']}")

    # YouTube title filter blocks poultry/ground-fowl videos
    assert YouTubeScout.is_title_allowed("Wild Chicken & Rooster Feeding 4K") is False
    assert YouTubeScout.is_title_allowed("Ostrich Running in Savanna 4K") is False
    assert YouTubeScout.is_title_allowed("Guineafowl Flock in Africa") is False


def test_rich_behavior_queries_vision_prioritization_and_audio_stream_picker(tmp_path: Path) -> None:
    """Verify behavior-rich queries, Vision behavior/vocalization parsing, Stage 2 clip priority, and audio stream picker."""
    from app.script_tts_engine import ScriptTTSEngine
    from app.vision_judge import sanitize_vision_payload
    from app.youtube_scout import pick_best_audio_stream_format, select_clips_for_download

    # 1. Category-tailored behavior queries preserve exact 3 base / 5 extended contract
    q_song = YouTubeScout.build_queries(
        {"common_name": "Common Nightingale", "scientific_name": "Luscinia megarhynchos", "category": "songbird"},
        include_extended=True,
    )
    q_raptor = YouTubeScout.build_queries(
        {"common_name": "Osprey", "scientific_name": "Pandion haliaetus", "category": "raptor"},
        include_extended=False,
    )
    q_seabird = YouTubeScout.build_queries(
        {"common_name": "Atlantic Puffin", "scientific_name": "Fratercula arctica", "category": "seabird"},
        include_extended=False,
    )
    assert len(q_song) == 5 and "singing" in q_song[1].lower() and "courtship" in q_song[1].lower()
    assert len(q_raptor) == 3 and "prey" in q_raptor[1].lower() and "nesting" in q_raptor[1].lower()
    assert len(q_seabird) == 3 and "colony" in q_seabird[1].lower() and "chicks" in q_seabird[1].lower()

    # 2. Vision payload parses behaviors & is_singing_clip and boosts dynamic behavior clip quality
    clean_pct, _, clips = sanitize_vision_payload(
        {
            "is_ai_generated": False,
            "clean_percentage": 90,
            "reject_reasons": [],
            "usable_clips": [
                {
                    "start_sec": 10.0,
                    "end_sec": 30.0,
                    "action_tag": "habitat_life",
                    "visual_quality_score": 6.0,
                    "behaviors": [],
                    "is_singing_clip": False,
                },
                {
                    "start_sec": 40.0,
                    "end_sec": 62.0,
                    "action_tag": "social_courtship",
                    "visual_quality_score": 8.6,
                    "behaviors": ["courtship_dance", "singing_calling"],
                    "is_singing_clip": True,
                },
                {
                    "start_sec": 80.0,
                    "end_sec": 110.0,
                    "action_tag": "foraging_ecology",
                    "visual_quality_score": 8.8,
                    "behaviors": ["feeding_chicks", "nest_eggs"],
                    "is_singing_clip": False,
                },
            ],
        },
        video_id="vidBehav",
        video_url="https://youtube.com/watch?v=vidBehav",
        video_duration=240.0,
    )
    assert clean_pct == 90.0
    assert len(clips) == 3
    vocal_clip = next(c for c in clips if c.has_bird_vocalization)
    assert "courtship_dance" in vocal_clip.behavior_highlights
    assert "singing_calling" in vocal_clip.behavior_highlights
    assert vocal_clip.visual_quality_score > 8.6

    # 3. select_clips_for_download ALWAYS preserves the vocalization clip even under a tight cap
    many_idle = [
        UsableClip("v1", "https://yt/v1", 400.0, i * 25.0, i * 25.0 + 22.0, "habitat_life", 6.2)
        for i in range(10)
    ]
    picked = select_clips_for_download([*many_idle, vocal_clip], max_total_sec=80.0)
    assert any(c.has_bird_vocalization for c in picked)

    # 4. Audio stream picker selects clean direct HTTPS m4a/aac audio-only stream
    audio_picked = pick_best_audio_stream_format(
        [
            {"vcodec": "avc1", "acodec": "none", "ext": "mp4", "protocol": "https", "url": "https://cdn/v.mp4"},
            {"vcodec": "none", "acodec": "opus", "ext": "webm", "protocol": "https", "abr": 128, "url": "https://cdn/a.webm"},
            {"vcodec": "none", "acodec": "mp4a.40.2", "ext": "m4a", "protocol": "https", "abr": 128, "url": "https://cdn/a.m4a", "http_headers": {"User-Agent": "UA"}},
        ]
    )
    assert audio_picked == ("https://cdn/a.m4a", "m4a", "UA")

    # 5. Script prompt celebrates ONLY behaviors actually captured in footage & adds vocalization lead-in when available
    db = DatabaseManager(tmp_path / "script_behav.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    eng = ScriptTTSEngine(db=db, quota_guard=qg)
    prompt = eng._build_script_prompt(
        {"common_name": "Superb Lyrebird", "scientific_name": "Menura novaehollandiae", "category": "songbird"},
        hook_archetype=("sensory_immersion", "Drop into sound."),
        cta_angle=("wonder_invite", "Invite like & subscribe."),
        target_duration_sec=65.0,
        has_vocalization_showcase=True,
        available_behaviors=("singing_calling", "nest_building", "courtship_dance"),
    )
    assert "building a nest" in prompt.lower()
    assert "courtship dance" in prompt.lower()
    assert "NATURAL BIRD-CALL SHOWCASE ENDING" in prompt


def test_end_to_end_bird_vocalization_showcase_zero_vo_overlap_before_cta(tmp_path: Path) -> None:
    """Verify bioacoustic gate, silence splice, ASS shift, and real FFmpeg render placing pure bird song before CTA."""
    import subprocess

    import imagehash
    import numpy as np
    import soundfile as sf

    from app import OUTPUT_DIR, resolve_binary
    from app.script_tts_engine import DocumentaryScript
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import VideoRenderer, build_final_ffmpeg_cmd
    from app.vocalization_engine import (
        analyze_bird_vocalization_audio,
        extract_and_verify_bird_vocalization,
        find_best_vocalization_window_in_signal,
        find_cta_split_timestamp,
        shift_ass_subtitles_for_vocalization,
        splice_silence_into_wav,
    )

    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available")

    # 1. Bioacoustic classifier separates genuine bird song/hoots from silence, wind noise, and bass music
    sr = 16000
    t4 = np.linspace(0.0, 4.4, int(sr * 4.4), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(99)
    env_chirp = ((np.sin(2 * np.pi * 1.4 * t4) > 0.25) & (np.sin(2 * np.pi * 5.0 * t4) > -0.2)).astype(np.float32)
    chirp_freq = 3100.0 + 700.0 * np.sin(2 * np.pi * 6.0 * t4)
    bird_sig = 0.24 * env_chirp * np.sin(2 * np.pi * np.cumsum(chirp_freq) / sr) + 0.006 * rng.normal(0, 1, t4.size)
    owl_sig = 0.20 * ((t4 % 1.3) < 0.42).astype(np.float32) * np.sin(2 * np.pi * 540.0 * t4) + 0.005 * rng.normal(0, 1, t4.size)
    silent_sig = 0.0004 * rng.normal(0, 1, t4.size)
    noise_sig = rng.normal(0, 0.14, t4.size).astype(np.float32)
    music_sig = 0.20 * np.sin(2 * np.pi * 95.0 * t4) + 0.16 * np.sin(2 * np.pi * 150.0 * t4) + 0.12 * np.sin(2 * np.pi * 330.0 * t4)

    assert analyze_bird_vocalization_audio(bird_sig, sr).accepted is True
    assert analyze_bird_vocalization_audio(owl_sig, sr).accepted is True
    assert analyze_bird_vocalization_audio(silent_sig, sr).accepted is False
    assert analyze_bird_vocalization_audio(noise_sig, sr).accepted is False
    assert analyze_bird_vocalization_audio(music_sig, sr).accepted is False

    # 2. Sliding window finds bird chirps in the second half of a 10s clip whose first half is silent
    full_10s = np.concatenate([np.zeros(int(sr * 5.0), dtype=np.float32), bird_sig, np.zeros(int(sr * 0.6), dtype=np.float32)])
    win = find_best_vocalization_window_in_signal(full_10s, sr=sr, window_sec=4.2, step_sec=1.0)
    assert win is not None
    assert 4.0 <= win[0] <= 5.8 and win[2].accepted is True

    # 3. CTA split point lands cleanly right BEFORE the spoken Like & Subscribe sentence
    words = [
        WordTiming("Nightingale", 0.2, 1.0),
        WordTiming("sings", 1.1, 1.8),
        WordTiming("at", 1.9, 2.2),
        WordTiming("dawn.", 2.3, 3.2),
        WordTiming("Now", 4.1, 4.5),
        WordTiming("listen", 4.6, 5.1),
        WordTiming("closely.", 5.2, 5.9),
        WordTiming("Tap", 6.2, 6.6),
        WordTiming("like", 6.7, 7.1),
        WordTiming("and", 7.2, 7.5),
        WordTiming("subscribe", 7.6, 8.4),
        WordTiming("today.", 8.5, 9.2),
    ]
    aligned = [
        AlignedSegment("hook_behavior", "Nightingale sings at dawn.", 0.0, 4.0),
        AlignedSegment("closing_shot", "Now listen closely. Tap like and subscribe today.", 4.0, 9.5),
    ]
    split_t = find_cta_split_timestamp(words, aligned, 9.5)
    assert 5.9 <= split_t <= 6.2

    # 4. Build real 9.5s narration WAV (steady 220 Hz voice tone) + .ass, verify silence splice & subtitle shift
    narr_sr = 24000
    t_narr = np.linspace(0.0, 9.5, int(narr_sr * 9.5), endpoint=False, dtype=np.float32)
    narr_wav = tmp_path / "narr.wav"
    sf.write(str(narr_wav), 0.18 * np.sin(2 * np.pi * 220.0 * t_narr), narr_sr, subtype="PCM_16")
    base_ass = generate_ass_subtitles(
        words,
        tmp_path / "base.ass",
        fallback_segments=aligned,
        video_hook="Voice of the Forest",
        cta_overlay="Like & Subscribe for Wild Birds",
        total_audio_duration=9.5,
    )

    spliced_wav = tmp_path / "spliced.wav"
    new_dur = splice_silence_into_wav(narr_wav, spliced_wav, insert_at_sec=split_t, silence_duration_sec=4.0)
    assert abs(new_dur - 13.5) < 0.02
    sp_data, sp_sr = sf.read(str(spliced_wav), dtype="float32")
    # Zero voice-over inside [split_t + 0.05, split_t + 3.95]!
    mid_slice = sp_data[int((split_t + 0.05) * sp_sr) : int((split_t + 3.95) * sp_sr)]
    assert float(np.max(np.abs(mid_slice))) < 1e-4

    shifted_ass = shift_ass_subtitles_for_vocalization(
        base_ass,
        tmp_path / "shifted.ass",
        insert_at_sec=split_t,
        vocal_duration_sec=4.0,
        species_name="Common Nightingale",
    )
    ass_txt = shifted_ass.read_text(encoding="utf-8")
    assert "VocalBadge" in ass_txt
    assert "♪ NATURAL CALL · COMMON NIGHTINGALE" in ass_txt

    # 5. Real FFmpeg end-to-end render with muxed bird-song video clip -> verify final MP4 audio spectrum!
    bird_wav_src = tmp_path / "bird_src.wav"
    t_clip = np.linspace(0.0, 12.0, int(sr * 12.0), endpoint=False, dtype=np.float32)
    env_c = ((np.sin(2 * np.pi * 1.4 * t_clip) > 0.25) & (np.sin(2 * np.pi * 5.0 * t_clip) > -0.2)).astype(np.float32)
    bird_12s = 0.28 * env_c * np.sin(2 * np.pi * 3200.0 * t_clip) + 0.005 * rng.normal(0, 1, t_clip.size)
    sf.write(str(bird_wav_src), bird_12s, sr, subtype="PCM_16")

    clip_main = tmp_path / "main_vid.mp4"
    clip_vocal = tmp_path / "vocal_vid.mp4"
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=15:duration=16", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip_main)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            ffmpeg_bin, "-y",
            "-f", "lavfi", "-i", "smptebars=size=360x640:rate=15:duration=12",
            "-i", str(bird_wav_src),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
            str(clip_vocal),
        ],
        check=True,
        capture_output=True,
    )

    dl_clips = [
        DownloadedClipSegment(clip_main, "vidMain", "hook_behavior", 8.8, 0.0, 15.5, 0.0, 15.5),
        DownloadedClipSegment(
            clip_vocal,
            "vidSong",
            "social_courtship",
            9.6,
            0.0,
            11.5,
            0.0,
            11.5,
            behavior_highlights=("singing_calling",),
            has_bird_vocalization=True,
            has_audio_track=True,
        ),
    ]

    db = DatabaseManager(tmp_path / "vocal_render.db")
    db.initialize()
    showcase = asyncio.run(
        extract_and_verify_bird_vocalization(
            species={"common_name": "Common Nightingale"},
            cleaned_clips=dl_clips,
            job_dir=tmp_path / "vjob",
            subtitle_engine=None,  # bypass model download in unit test; acoustic check runs in full
            db=db,
            target_duration_sec=4.0,
        )
    )
    assert showcase is not None
    assert showcase.audio_wav_path.exists()
    assert abs(showcase.duration - 4.0) < 0.15
    showcase.insert_at_sec = split_t

    script = DocumentaryScript(
        title="The Melodious Common Nightingale",
        description="Hear the wild nightingale sing. #WildBirds",
        hashtags=["#WildBirds"],
        segments=[
            ScriptSegment("hook_behavior", "Nightingale sings at dawn."),
            ScriptSegment("closing_shot", "Now listen closely. Tap like and subscribe today."),
        ],
        script_model_used="test-model",
        total_words=12,
        video_hook="Voice of the Forest",
        thumbnail_hook="Master of Night Song",
        cta_overlay="Like & Subscribe for Wild Birds",
    )
    species = {"id": 888, "common_name": "Pytest Vocal Nightingale", "scientific_name": "Luscinia testus", "category": "songbird"}
    renderer = VideoRenderer(db=db, target_resolution=(360, 640), fps=15, encoder_preference=["libx264"])

    # Verify build_final_ffmpeg_cmd includes ambience/music ducking window during natural bird call
    cmd_check = build_final_ffmpeg_cmd(
        encoder=renderer.encoder,
        concat_list_path=tmp_path / "c.txt",
        master_wav_path=spliced_wav,
        ambience_path=spliced_wav,
        music_path=None,
        local_ass_name="shifted.ass",
        duration_sec=13.5,
        fps=15,
        mp4_path=tmp_path / "out.mp4",
        vocal_start_sec=split_t,
        vocal_duration_sec=showcase.duration,
    )
    assert "between(t," in " ".join(cmd_check)

    class _PassAllJudge:
        async def audit_rendered_shots(self, *, shot_paths, out_shot_phashes=None, **_kw):
            if out_shot_phashes is not None:
                for i in range(len(shot_paths)):
                    # Distinct hashes so dedup passes
                    bits = np.zeros((8, 8), dtype=bool)
                    bits[i % 8, :] = True
                    out_shot_phashes[i] = [imagehash.ImageHash(bits)]
            return {i: (True, "") for i in range(len(shot_paths))}

    out_dir_1: Path | None = None
    out_dir_2: Path | None = None
    try:
        res = asyncio.run(
            renderer.render_final_short(
                species=species,
                script=script,
                aligned_segments=aligned,
                downloaded_clips=dl_clips,
                master_wav_path=narr_wav,
                ass_path=base_ass,
                audio_duration_sec=9.5,
                job_dir=tmp_path / "render_with_vocal",
                clean_score_avg=92.0,
                candidates_used=2,
                source_video_ids=["vidMain", "vidSong"],
                vision_model_used="test-vision",
                tts_engine_used="test-tts",
                vision_judge=_PassAllJudge(),
                vocalization_showcase=showcase,
            )
        )
        out_dir_1 = res.output_dir
        assert res.mp4_path.exists()
        assert abs(res.duration_sec - (9.5 + showcase.duration)) < 0.25
        meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
        assert meta["technical"]["vocalization_showcase"]["enabled"] is True
        seg_tags = [s["action_tag"] for s in meta["segments"]]
        assert "bird_vocalization" in seg_tags
        assert seg_tags[-1] == "closing_shot"
        assert seg_tags[-2] == "bird_vocalization"

        # Verify actual rendered MP4 audio spectrum: bird 3.2kHz dominates vocal window; 220Hz voice-over is absent during it and returns after!
        rendered_wav = tmp_path / "rendered_audio.wav"
        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(res.mp4_path), "-vn", "-ac", "1", "-ar", "16000", str(rendered_wav)],
            check=True,
        )
        rdata, rsr = sf.read(str(rendered_wav), dtype="float32")
        v_st = meta["technical"]["vocalization_showcase"]["start_sec"]
        v_du = meta["technical"]["vocalization_showcase"]["duration_sec"]

        def _band_energy(chunk: np.ndarray, lo: float, hi: float) -> float:
            spec = np.abs(np.fft.rfft(chunk)) ** 2
            fr = np.fft.rfftfreq(chunk.size, d=1.0 / float(rsr))
            return float(spec[(fr >= lo) & (fr <= hi)].sum())

        vocal_chunk = rdata[int((v_st + 0.5) * rsr) : int((v_st + v_du - 0.5) * rsr)]
        cta_chunk = rdata[int((v_st + v_du + 0.4) * rsr) : int((v_st + v_du + 2.2) * rsr)]
        assert _band_energy(vocal_chunk, 2900, 3500) > 20.0 * _band_energy(vocal_chunk, 180, 260)
        assert _band_energy(cta_chunk, 180, 260) > 10.0 * _band_energy(cta_chunk, 2900, 3500)

        # Graceful fallback check: if Final Shot Gate rejects the vocalization shot, render STILL succeeds cleanly at 9.5s!
        class _RejectVocalShotJudge:
            async def audit_rendered_shots(self, *, shot_paths, out_shot_phashes=None, **_kw):
                if out_shot_phashes is not None:
                    for i in range(len(shot_paths)):
                        bits = np.zeros((8, 8), dtype=bool)
                        bits[i % 8, :] = True
                        out_shot_phashes[i] = [imagehash.ImageHash(bits)]
                # Flag the vocalization shot (second-to-last shot) as dirty human
                res_map = {i: (True, "") for i in range(len(shot_paths))}
                res_map[len(shot_paths) - 2] = (False, "human: presenter")
                return res_map

        res_fb = asyncio.run(
            renderer.render_final_short(
                species=species,
                script=script,
                aligned_segments=aligned,
                downloaded_clips=dl_clips,
                master_wav_path=narr_wav,
                ass_path=base_ass,
                audio_duration_sec=9.5,
                job_dir=tmp_path / "render_vocal_fallback",
                clean_score_avg=92.0,
                candidates_used=2,
                source_video_ids=["vidMain", "vidSong"],
                vision_model_used="test-vision",
                tts_engine_used="test-tts",
                vision_judge=_RejectVocalShotJudge(),
                vocalization_showcase=showcase,
            )
        )
        out_dir_2 = res_fb.output_dir
        assert res_fb.mp4_path.exists()
        assert abs(res_fb.duration_sec - 9.5) < 0.25
        meta_fb = json.loads(res_fb.metadata_path.read_text(encoding="utf-8"))
        assert meta_fb["technical"]["vocalization_showcase"]["enabled"] is False
    finally:
        for d in (out_dir_1, out_dir_2):
            if d is not None and d.parent == OUTPUT_DIR:
                safe_cleanup(d)


def test_anti_monotony_scene_variety_capping_topup_and_alternation(tmp_path: Path) -> None:
    """Verify 1-scene continuous videos never pass alone, get capped, and shot planner alternates visual scenes."""
    import numpy as np
    from PIL import Image, ImageDraw

    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import plan_visual_shots_with_reserve, summarize_scene_variety
    from app.vision_judge import (
        cap_monotonous_candidate_clips,
        cluster_visual_scenes,
    )

    rng = np.random.default_rng(321)

    def _make_scene_img(name: str, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int], bird_x: int) -> Path:
        im = Image.new("RGB", (240, 240))
        d = ImageDraw.Draw(im)
        d.rectangle([(0, 0), (240, 120)], fill=top_rgb)
        d.rectangle([(0, 120), (240, 240)], fill=bot_rgb)
        d.ellipse([(bird_x, 85), (bird_x + 48, 155)], fill=(230, 225, 210), outline=(30, 30, 30), width=3)
        arr = np.asarray(im, dtype=np.float32) + rng.normal(0.0, 5.0, (240, 240, 3))
        out = tmp_path / name
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(out, format="JPEG", quality=90)
        return out

    # 1. Same habitat (green reeds + blue river) with bird moving across frame -> still 1 single scene cluster!
    s1_a = _make_scene_img("river_a.jpg", (50, 145, 55), (25, 85, 175), 40)
    s1_b = _make_scene_img("river_b.jpg", (54, 140, 58), (28, 82, 172), 110)
    s1_c = _make_scene_img("river_c.jpg", (48, 148, 52), (24, 88, 178), 165)
    n_same, cl_same = cluster_visual_scenes([s1_a, s1_b, s1_c], similarity_threshold=0.84)
    assert n_same == 1 and cl_same == [0, 0, 0]

    # 4 genuinely different habitats -> 4 distinct visual scene clusters
    s2 = _make_scene_img("sky.jpg", (135, 195, 245), (120, 180, 235), 90)
    s3 = _make_scene_img("desert.jpg", (215, 175, 95), (185, 130, 65), 100)
    s4 = _make_scene_img("night_pine.jpg", (20, 42, 32), (38, 28, 22), 80)
    n_div, cl_div = cluster_visual_scenes([s1_a, s1_b, s2, s3, s4], similarity_threshold=0.84)
    assert n_div == 4 and len(set(cl_div)) == 4

    # 2. Monotonous 1-scene 180s clip gets capped to <= 23s; 5-scene multi-angle video stays uncapped
    mono_clips = [UsableClip("vMono", "https://yt/vMono", 220.0, 5.0, 185.0, "foraging_ecology", 9.0)]
    capped_1 = cap_monotonous_candidate_clips(mono_clips, distinct_scene_count=1, max_per_scene_sec=22.0)
    assert sum(c.duration for c in capped_1) <= 23.0
    uncapped_5 = cap_monotonous_candidate_clips(mono_clips, distinct_scene_count=5, max_per_scene_sec=22.0)
    assert abs(sum(c.duration for c in uncapped_5) - 180.0) < 0.01

    # 3. evaluate_accumulation refuses 1-video direct pass when distinct_scene_count < 5, forcing multi-video combo
    db = DatabaseManager(tmp_path / "variety.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)

    cand_mono = EvaluatedCandidate(
        index=1,
        video_id="vMono",
        video_url="https://yt/vMono",
        title="Single Tripod Heron",
        duration_sec=200.0,
        grid_path=s1_a,
        grid_web_url="/temp/g1.jpg",
        clean_percentage=92.0,
        usable_seconds=135.0,
        reject_reasons=[],
        usable_clips=mono_clips,
        verdict="rejected",
        vision_model_used="test-vision",
        distinct_scene_count=2,
    )
    assert judge.evaluate_accumulation([cand_mono]).passed is False

    cand_second = EvaluatedCandidate(
        index=2,
        video_id="vSecond",
        video_url="https://yt/vSecond",
        title="Heron Flying & Nesting",
        duration_sec=210.0,
        grid_path=s2,
        grid_web_url="/temp/g2.jpg",
        clean_percentage=84.0,
        usable_seconds=65.0,
        reject_reasons=[],
        usable_clips=[UsableClip("vSecond", "https://yt/vSecond", 210.0, 10.0, 75.0, "habitat_life", 8.9)],
        verdict="rejected",
        vision_model_used="test-vision",
        distinct_scene_count=3,
    )
    assert judge.evaluate_accumulation([cand_mono, cand_second]).passed is True

    cand_rich = EvaluatedCandidate(
        index=1,
        video_id="vRich",
        video_url="https://yt/vRich",
        title="BBC Multi-Scene Documentary",
        duration_sec=300.0,
        grid_path=s2,
        grid_web_url="/temp/g3.jpg",
        clean_percentage=88.0,
        usable_seconds=140.0,
        reject_reasons=[],
        usable_clips=mono_clips,
        verdict="rejected",
        vision_model_used="test-vision",
        distinct_scene_count=6,
    )
    assert judge.evaluate_accumulation([cand_rich]).passed is True

    # 4. summarize_scene_variety caps single-scene supply so 90s of 1 scene only counts as 22s diverse supply
    f_a = tmp_path / "a.mp4"
    f_b = tmp_path / "b.mp4"
    f_c = tmp_path / "c.mp4"
    for fp in (f_a, f_b, f_c):
        fp.write_bytes(b"0")

    one_scene_dl = [
        DownloadedClipSegment(f_a, "vidA", "habitat_life", 9.0, 0.0, 48.0, 0.0, 48.0, scene_cluster_id=0),
        DownloadedClipSegment(f_a, "vidA", "habitat_life", 8.8, 50.0, 95.0, 50.0, 95.0, scene_cluster_id=0),
    ]
    n_sc, div_sec = summarize_scene_variety(one_scene_dl, max_single_scene_sec=22.0)
    assert n_sc == 1 and div_sec == 22.0

    # 5. Shot planner uses brisk multi-scene cuts & NEVER schedules the same scene back-to-back when alternatives exist
    multi_dl = [
        DownloadedClipSegment(f_a, "vidA", "habitat_life", 9.2, 0.0, 30.0, 0.0, 30.0, scene_cluster_id=0),
        DownloadedClipSegment(f_b, "vidB", "habitat_life", 9.0, 0.0, 30.0, 0.0, 30.0, scene_cluster_id=1),
        DownloadedClipSegment(f_c, "vidC", "habitat_life", 8.9, 0.0, 30.0, 0.0, 30.0, scene_cluster_id=2),
    ]
    segs = [
        AlignedSegment("hook_behavior", "Hook.", 0.0, 11.0),
        AlignedSegment("habitat_life", "Habitat.", 11.0, 23.0),
        AlignedSegment("social_courtship", "Dance.", 23.0, 35.0),
    ]
    planned, _ = plan_visual_shots_with_reserve(segs, multi_dl, scene_cuts_by_file={})
    # 35s across non-foraging segments produces >= 8 brisk cuts (avg ~4.1s, never sluggish 9s holds)
    assert len(planned) >= 8
    scene_keys = [(p.clip.video_id, p.clip.scene_cluster_id) for p in planned]
    assert len(set(scene_keys)) == 3
    for prev_k, next_k in zip(scene_keys, scene_keys[1:]):
        assert prev_k != next_k, f"Back-to-back identical scene scheduled: {scene_keys}"


def test_timeout_failover_false_ai_guard_and_cross_clip_reserve_rescue(tmp_path: Path) -> None:
    """Verify hung-model timeout failover, false Stage-1 AI flag override, query dedup, and cross-clip reserve rescue."""
    import time

    from app.video_renderer import DownloadedClipSegment, pop_fresh_reserve_span
    from app.vision_judge import sanitize_vision_payload

    # 1. QuotaGuard immediately times out a hung primary model, puts it on 503 cooldown, and fails over to backup
    db = DatabaseManager(tmp_path / "timeout_guard.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    called_models: list[str] = []

    def _hanging_primary_then_fast_backup(model_id: str) -> str:
        called_models.append(model_id)
        if len(called_models) == 1:
            time.sleep(0.45)
            return "too_late"
        return f"ok:{model_id}"

    result, used_model = asyncio.run(
        qg.execute_with_routing(
            "vision",
            _hanging_primary_then_fast_backup,
            call_timeout_sec=0.12,
        )
    )
    assert len(called_models) == 2
    assert called_models[0] != called_models[1]
    assert used_model == called_models[1]
    assert result == f"ok:{used_model}"

    # 2. sanitize_vision_payload overrides hallucinated is_ai_generated=True when reasons ONLY describe text/presenter,
    #    while strictly blocking genuine AI/CGI or empty-reason is_ai_generated=True payloads.
    clean_pct_ok, reasons_ok, clips_ok = sanitize_vision_payload(
        {
            "is_ai_generated": True,
            "clean_percentage": 76.0,
            "reject_reasons": [
                "Panel 00:19 contains hardcoded text overlay",
                "Panel 02:10 shows human presenter",
            ],
            "usable_clips": [
                {
                    "start_sec": 28.0,
                    "end_sec": 64.0,
                    "action_tag": "foraging_ecology",
                    "visual_quality_score": 8.9,
                }
            ],
        },
        video_id="realBirdVid1",
        video_url="https://youtube.com/watch?v=realBirdVid1",
        video_duration=180.0,
    )
    assert clean_pct_ok == 76.0
    assert len(clips_ok) == 1
    assert not any("ai_generated" in r.lower() for r in reasons_ok)

    clean_pct_ai, reasons_ai, clips_ai = sanitize_vision_payload(
        {
            "is_ai_generated": True,
            "clean_percentage": 92.0,
            "reject_reasons": ["Plastic waxy feathers and synthetic Sora AI motion morphing"],
            "usable_clips": [
                {
                    "start_sec": 5.0,
                    "end_sec": 45.0,
                    "action_tag": "habitat_life",
                    "visual_quality_score": 9.1,
                }
            ],
        },
        video_id="fakeAiVid1",
        video_url="https://youtube.com/watch?v=fakeAiVid1",
        video_duration=180.0,
    )
    assert clean_pct_ai == 0.0
    assert clips_ai == []
    assert any("ai_generated_video_rejected" in r for r in reasons_ai)

    # 3. pop_fresh_reserve_span jumps immediately to a DIFFERENT clip/video/scene instead of repeating slices
    #    from an already-flagged clip (even when that flagged clip has matching preferred_action_tag!)
    f_dup = tmp_path / "dup_clip.mp4"
    f_alt = tmp_path / "distinct_clip.mp4"
    f_dup.write_bytes(b"0")
    f_alt.write_bytes(b"0")

    reserve_pool = [
        DownloadedClipSegment(
            f_dup,
            "vidSame",
            "foraging_ecology",
            9.5,
            0.0,
            24.0,
            0.0,
            24.0,
            scene_cluster_id=0,
        ),
        DownloadedClipSegment(
            f_alt,
            "vidOther",
            "habitat_life",
            8.7,
            0.0,
            18.0,
            0.0,
            18.0,
            scene_cluster_id=2,
        ),
    ]
    popped = pop_fresh_reserve_span(
        reserve_pool,
        4.2,
        preferred_action_tag="foraging_ecology",
        avoid_video_ids=("vidSame",),
        avoid_file_paths=(str(f_dup),),
        avoid_scene_keys=(("vidSame", 0),),
    )
    assert popped is not None
    chosen_clip, _ = popped
    assert chosen_clip.video_id == "vidOther"
    assert chosen_clip.file_path == f_alt



def test_clipper_director_behavior_labeling_balancing_and_narration_matched_cut(tmp_path: Path) -> None:
    """Professional-clipper brain: dense behavior labels, text->behavior matching, targeted queries, balanced
    selection and a director-style cut that alternates behaviors and follows the narration."""
    from app.clipper_director import (
        balance_clips_by_behavior,
        build_behavior_queries,
        count_distinct_behaviors,
        director_report,
        infer_behaviors_from_text,
        missing_behaviors,
        summarize_behavior_coverage,
    )
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import plan_visual_shots_with_reserve
    from app.youtube_scout import select_clips_for_download
    from app.vision_judge import normalize_behavior_highlights

    # 1. Behavior taxonomy aliases (new tags win over generic 'nest'/'feed'/'display' keys)
    assert normalize_behavior_highlights("building nest with twigs") == ("nest_building",)
    assert normalize_behavior_highlights("chasing rival away") == ("territorial_chase",)
    assert normalize_behavior_highlights(["bathing", "singing"]) == ("bathing_preening", "singing_calling")
    assert normalize_behavior_highlights("incubating eggs") == ("nest_eggs",)

    # 2. Dense per-tile behavior label parsed from audit payload (resting -> 'resting_perching', junk -> '')
    verdicts = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {"tile": 1, "clean": True, "has_bird": True, "has_bird_face": True, "behavior": "singing_calling"},
                {"tile": 2, "clean": True, "has_bird": True, "has_bird_face": True, "behavior": "resting_perching"},
                {"tile": 3, "clean": True, "has_bird": True, "has_bird_face": True, "behavior": "flying"},
                {"tile": 4, "clean": True, "has_bird": True, "has_bird_face": True},
            ]
        },
        4,
    )
    assert [v.behavior for v in verdicts] == ["singing_calling", "resting_perching", "flight_soaring", ""]

    # 3. Narration text -> desired footage behaviors
    assert infer_behaviors_from_text("The male sings from dawn to defend his territory.")[0] in (
        "singing_calling",
        "territorial_chase",
    )
    assert "hunting_foraging" in infer_behaviors_from_text("It dives and catches fish in one strike.")
    assert "nest_building" in infer_behaviors_from_text("She weaves twigs to build the nest.")
    assert infer_behaviors_from_text("") == ()

    # 4. Coverage, missing behaviors and targeted YouTube queries per bird category
    f = tmp_path / "c.mp4"
    f.write_bytes(b"0")
    mk = lambda vid, beh, a, b, q=8.0: DownloadedClipSegment(  # noqa: E731
        f, vid, "habitat_life", q, a, b, a, b, behavior_highlights=beh
    )
    pool = [
        mk("v1", ("singing_calling",), 0.0, 12.0),
        mk("v1", (), 20.0, 60.0),
        mk("v2", ("flight_soaring",), 0.0, 10.0),
        mk("v2", ("hunting_foraging",), 20.0, 30.0),
    ]
    cov = summarize_behavior_coverage(pool)
    assert cov == {"singing_calling": 12.0, "flight_soaring": 10.0, "hunting_foraging": 10.0}
    assert count_distinct_behaviors(cov) == 3
    sp = {"common_name": "Common Nightingale", "category": "songbird"}
    miss = missing_behaviors(sp, cov, limit=3)
    assert "singing_calling" not in miss and miss[0] == "courtship_dance"
    qs = build_behavior_queries(sp, miss, limit=2)
    assert len(qs) == 2 and all(q.startswith("Common Nightingale ") for q in qs)

    # 5. Stage-2 selection guarantees every behavior is downloaded before idle perching fills the budget
    cands = [UsableClip("vx", "u", 600.0, 0.0, 70.0, "habitat_life", 9.9)]  # long idle clip
    for i, beh in enumerate(("singing_calling", "hunting_foraging", "flight_soaring", "nest_building", "courtship_dance")):
        cands.append(
            UsableClip("vx", "u", 600.0, 100.0 + i * 40, 112.0 + i * 40, "social_courtship", 8.0, behavior_highlights=(beh,))
        )
    sel = select_clips_for_download(cands, max_total_sec=70.0)
    sel_behs = {b for c in sel for b in c.behavior_highlights}
    assert sel_behs == {"singing_calling", "hunting_foraging", "flight_soaring", "nest_building", "courtship_dance"}
    bal = balance_clips_by_behavior(pool, 25.0)
    assert {b for c in bal for b in c.behavior_highlights} == {"singing_calling", "flight_soaring", "hunting_foraging"}

    # 6. Director cut: footage follows narration, never repeats a behavior back-to-back, idle clips used last
    files = []
    for i in range(10):
        fp = tmp_path / f"d{i}.mp4"
        fp.write_bytes(b"0")
        files.append(fp)
    clips = [
        DownloadedClipSegment(files[0], "va", "habitat_life", 7.0, 0.0, 30.0, 0.0, 30.0, scene_cluster_id=0),  # idle
    ]
    for n, beh in enumerate(("hunting_foraging", "singing_calling", "flight_soaring", "feeding_chicks")):
        for rep_i in range(2):
            clips.append(
                DownloadedClipSegment(
                    files[1 + n * 2 + rep_i], f"v{n}{rep_i}", "habitat_life", 8.0, 0.0, 30.0, 0.0, 30.0,
                    behavior_highlights=(beh,), scene_cluster_id=10 + n * 2 + rep_i,
                )
            )
    segs = [
        AlignedSegment("hook_behavior", "It sings its heart out at night.", 0.0, 8.0),
        AlignedSegment("habitat_life", "Then it dives to catch fish.", 8.0, 16.0),
        AlignedSegment("social_courtship", "Parents feed hungry chicks.", 16.0, 24.0),
        AlignedSegment("closing_shot", "It soars across the sky.", 24.0, 32.0),
    ]
    planned, _ = plan_visual_shots_with_reserve(segs, clips, scene_cuts_by_file={})
    want = {
        0: "singing_calling",
        1: "hunting_foraging",
        2: "feeding_chicks",
        3: "flight_soaring",
    }
    for sh in planned:
        assert sh.clip.behavior_highlights == (want[sh.segment_index],), (
            sh.segment_index,
            sh.clip.behavior_highlights,
        )
    seg_seq = [planned[0].segment_index] + [
        b.segment_index for a, b in zip(planned, planned[1:]) if a.segment_index != b.segment_index
    ]
    assert seg_seq == [0, 1, 2, 3]
    # visually distinct scenes back-to-back (never the same scene twice in a row)
    for a, b in zip(planned, planned[1:]):
        assert (a.clip.video_id, a.clip.scene_cluster_id) != (b.clip.video_id, b.clip.scene_cluster_id)
    rep = director_report(planned)
    assert rep["distinct_active_behaviors"] == 4 and rep["active_behavior_share"] == 1.0


def test_multilingual_owl_block_species_relevance_and_predownload_gemini_ai_triage(tmp_path: Path) -> None:
    """Verify multilingual owl blocking, zero-cost species relevance filter, and pre-download Gemini AI triage."""
    from PIL import Image

    from app.vision_judge import PreTriageVerdict
    from data.seed_species import (
        SEED_SPECIES,
        VALID_CATEGORIES,
        build_expansion_prompt,
        detect_owl_multilingual_signal,
        is_excluded_owl,
        sanitize_species_batch,
    )

    # 1. Seed & category pool strictly exclude all owls while keeping 160 active wild diurnal birds
    assert "owl" not in VALID_CATEGORIES
    assert len(SEED_SPECIES) == 160
    for cm, sc, ct in SEED_SPECIES:
        assert is_excluded_owl(cm, sc, ct) is False, f"Owl leaked into SEED_SPECIES: {cm}"

    # 2. Multilingual owl detection blocks 16+ languages without false-blocking 'waterfowl' / 'bowl' / real birds
    blocked_owl_titles = [
        "Snowy Owl Flying in Arctic Tundra 4K",
        "Spotted Owlet Feeding Chicks",
        "Burung Hantu Serak Jawa di Alam Liar 4K",
        "Suara Burung Celepuk di Malam Hari",
        "Búho Real Cazando en el Bosque 4K",
        "Lechuza Común en la Naturaleza",
        "Hibou Grand-Duc et Chouette Effraie 4K",
        "Schleiereule und Uhu im Wald 4K",
        "Coruja Buraqueira na Natureza 4K",
        "Gufo Reale e Barbagianni 4K",
        "Kerkuil en Bosuil in Nederland",
        "Дикая сова и филин в лесу 4K",
        "野生のフクロウとミミズク 4K",
        "야생 부엉이와 올빼미 4K",
        "野生猫头鹰 4K 纪录片",
        "بومة برية في الغابة 4K",
        "जंगल में उल्लू 4K",
        "นกฮูกป่า 4K",
        "Chim cú mèo ngoài tự nhiên 4K",
        "Vahşi Baykuş Belgeseli 4K",
        "Sowa Puchacz w Lesie 4K",
        "Strix nebulosa in the wild 4K",
    ]
    for title in blocked_owl_titles:
        assert detect_owl_multilingual_signal(title) is not None, f"Missed owl title: {title}"
        assert YouTubeScout.is_title_allowed(title) is False, f"Title filter did not block owl: {title}"

    safe_bird_titles = [
        "Wild Waterfowl Migration Over Northern Lakes 4K",
        "Harpy Eagle Wild Behavior in Rainforest Canopy 4K",
        "Common Kingfisher Diving Into River 4K",
        "European Bee-eater Catching Insects in Wild 4K",
        "Great Crested Grebe Courtship Dance 4K",
    ]
    for title in safe_bird_titles:
        assert detect_owl_multilingual_signal(title) is None, f"False owl match on: {title}"
        assert YouTubeScout.is_title_allowed(title) is True, f"False title block on: {title}"

    # 3. Expander sanitizer & DB sync exclude owls and never pick owls from queue
    sanitized = sanitize_species_batch(
        [
            {"common_name": "Barn Owl", "scientific_name": "Tyto alba", "category": "owl"},
            {"common_name": "Burung Hantu Celepuk", "scientific_name": "Otus lempiji", "category": "exotic"},
            {"common_name": "Great Grey Owl", "scientific_name": "Strix nebulosa", "category": "raptor"},
            {"common_name": "Azure Kingfisher", "scientific_name": "Ceyx azureus", "category": "exotic"},
        ]
    )
    assert [r[0] for r in sanitized] == ["Azure Kingfisher"]
    assert "ALL OWLS" in build_expansion_prompt(["Harpy Eagle"])

    db = DatabaseManager(tmp_path / "owl_block.db")
    db.initialize()
    db.add_species_batch(
        [
            ("Snowy Owl", "Bubo scandiacus", "owl"),
            ("Elf Owl", "Micrathene whitneyi", "owl"),
            ("Harpy Eagle", "Harpia harpyja", "raptor"),
        ]
    )
    stats = db.sync_true_bird_species_pool()
    assert stats["excluded_owls"] == 2
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    sm = SpeciesManager(db=db, quota_guard=qg)
    for _ in range(10):
        picked = sm.pick_next_species()
        assert picked is not None
        assert is_excluded_owl(picked["common_name"], picked["scientific_name"], picked["category"]) is False
        db.mark_species_completed(picked["id"], tmp_path / f"done_{picked['id']}")

    # 4. Species relevance filter drops spiders, cockatiels, pigeons, and explicit wrong sibling species at $0
    bee = {"common_name": "European Bee-eater", "scientific_name": "Merops apiaster", "category": "exotic"}
    assert YouTubeScout.is_title_species_relevant("European Bee Eaters of Cyprus 4K", bee) is True
    assert YouTubeScout.is_title_species_relevant("Spider Dances For His Life!! | BBC", bee) is False
    assert YouTubeScout.is_title_species_relevant("Wood Pigeon Courtship | Hopping", bee) is False
    assert YouTubeScout.is_title_species_relevant("Blue cheeked bee eater 4K", bee) is False

    kite = {"common_name": "Black Kite", "scientific_name": "Milvus migrans", "category": "raptor"}
    assert YouTubeScout.is_title_species_relevant("Black Kite - Hunters of the skies", kite) is True
    assert YouTubeScout.is_title_species_relevant("Things you need to know about RED KITES!", kite) is False
    assert YouTubeScout.is_title_species_relevant("Swallow-Tailed Kite's Perfect Flight", kite) is False

    kf = {"common_name": "Common Kingfisher", "scientific_name": "Alcedo atthis", "category": "exotic"}
    assert YouTubeScout.is_title_species_relevant("Kingfisher: Fish Get Less Than a Second", kf) is True
    assert YouTubeScout.is_title_species_relevant("Collared Kingfisher: Finding a Mate", kf) is False
    assert YouTubeScout.is_title_species_relevant("White-throated Kingfisher Courtship Behavior", kf) is False

    cock = {"common_name": "Red-tailed Black Cockatoo", "scientific_name": "Calyptorhynchus banksii", "category": "parrot"}
    assert YouTubeScout.is_title_species_relevant("Training a Cockatiel: What You Need to Know", cock) is False
    assert YouTubeScout.is_title_species_relevant("Black Palm Cockatoo- World of Birds 4K", cock) is False
    assert YouTubeScout.is_title_species_relevant("Glossy Black-Cockatoo on Kangaroo Island 4K", cock) is False
    assert YouTubeScout.is_title_species_relevant("Red-tailed Black Cockatoo Flock in Wild 4K", cock) is True

    # 5. Gemini Pre-Download AI Triage blocks AI & wrong-species videos BEFORE _inspect_video_streams / frame sampling
    parsed_tri = VisionJudge.parse_pretriage_payload(
        {
            "videos": [
                {"video": 1, "pass": False, "is_ai_or_cgi": True, "reason": "Plastic waxy Sora AI bird"},
                {"video": 2, "pass": True, "is_ai_or_cgi": False, "is_wrong_species_or_owl": False, "reason": ""},
                {"video": 3, "pass": False, "is_ai_or_cgi": False, "is_wrong_species_or_owl": True, "reason": "Shows owl"},
            ]
        },
        ["aiVid001", "realVid002", "owlVid003"],
    )
    assert parsed_tri["aiVid001"].passed is False and parsed_tri["aiVid001"].is_ai_or_cgi is True
    assert parsed_tri["realVid002"].passed is True
    assert parsed_tri["owlVid003"].passed is False and parsed_tri["owlVid003"].is_wrong_species_or_owl is True

    scout = YouTubeScout(db=db)
    probed_ids: list[str] = []

    async def _fake_search(_q, cancel_event=None):
        return [
            {"id": "aiVid001", "title": "European Bee-eater Nesting 4K", "duration": 240},
            {"id": "realVid002", "title": "European Bee-eater Wild Flight 4K", "duration": 260},
            {"id": "spider003", "title": "Spider Dances For His Life!!", "duration": 220},
        ]

    def _fake_thumbs(vid: str, out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        fp = out_dir / f"{vid}_1.jpg"
        Image.new("RGB", (240, 135), color=(50, 110, 60)).save(fp, format="JPEG")
        return [fp]

    async def _fake_inspect(vid: str, **_kwargs):
        probed_ids.append(vid)
        return None  # Stop after proving only realVid002 ever reaches stream probing!

    class _StubJudge:
        max_candidates_per_species = 3
        min_source_video_duration_sec = 150.0
        max_source_video_duration_sec = 900.0
        target_clean_duration_sec = 110.0

        async def triage_thumbnails_for_ai_and_relevance(self, *, candidates, **_kwargs):
            return {
                "aiVid001": PreTriageVerdict("aiVid001", passed=False, is_ai_or_cgi=True, reason="AI CGI feathers"),
                "realVid002": PreTriageVerdict("realVid002", passed=True),
            }

    scout._search_flat_metadata = _fake_search  # type: ignore[method-assign]
    scout._fetch_preview_thumbnails_sync = _fake_thumbs  # type: ignore[method-assign]
    scout._inspect_video_streams = _fake_inspect  # type: ignore[method-assign]

    asyncio.run(
        scout.scout_and_judge_species(
            species=bee,
            job_id="triage_test",
            job_dir=tmp_path / "triage_job",
            vision_judge=_StubJudge(),  # type: ignore[arg-type]
        )
    )
    # Neither spider003 (filtered at $0) nor aiVid001 (blocked by Gemini pre-triage) EVER reached _inspect_video_streams!
    assert probed_ids == ["realVid002"]
    assert db.is_video_processed("aiVid001") is True


def test_local_only_kokoro_sky_skips_gemini_tts_completely(tmp_path: Path) -> None:
    """Verify local_only TTS mode uses Kokoro 'af_sky' (or 'sky' alias), NEVER calls Gemini TTS, and logs $0 cost."""
    import numpy as np

    from app.cost_tracker import JobCostTracker
    from app.quota_guard import FALLBACK_LOCAL_ONLY
    from app.script_tts_engine import DocumentaryScript, ScriptSegment, ScriptTTSEngine

    db = DatabaseManager(tmp_path / "kokoro_sky.db")
    db.initialize()
    cfg_path = _copy_settings(tmp_path)
    qg = QuotaGuard(db=db, config_path=cfg_path)

    assert qg.tts_fallback_mode == FALLBACK_LOCAL_ONLY
    assert qg.tts_config["kokoro_voice"] == "af_sky"
    assert qg.local_tts_fallback_active is True

    engine = ScriptTTSEngine(db=db, quota_guard=qg)
    gemini_called = {"n": 0}
    kokoro_calls: list[tuple[str, float, str]] = []

    async def _forbid_gemini(**_kwargs):
        gemini_called["n"] += 1
        raise AssertionError("Gemini TTS must NEVER be called in local_only mode!")

    class _FakeKokoro:
        def get_voices(self):
            return ["af_heart", "af_sky", "bm_george"]

        def create(self, text: str, voice: str, speed: float, lang: str):
            kokoro_calls.append((voice, speed, lang))
            sr = 24000
            t = np.linspace(0.0, 0.35, int(sr * 0.35), dtype=np.float32)
            return (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr

    engine._synthesize_gemini_1call = _forbid_gemini  # type: ignore[method-assign]
    engine._get_kokoro_engine = lambda cancel_event=None: _FakeKokoro()  # type: ignore[method-assign]

    script = DocumentaryScript(
        title="Test Sky Voice",
        description="Test #WildBirds",
        hashtags=["#WildBirds"],
        segments=[ScriptSegment(tag, f"Segment line for {tag}.") for tag in ACTION_TAGS],
        script_model_used="test-script",
        total_words=24,
    )
    tracker = JobCostTracker()
    res = asyncio.run(
        engine.synthesize_master_narration(
            script=script,
            job_dir=tmp_path / "job_sky",
            cost_tracker=tracker,
        )
    )
    assert gemini_called["n"] == 0
    assert len(kokoro_calls) == 6
    assert all(v == "af_sky" and lang == "en-us" for v, _, lang in kokoro_calls)
    assert res.tts_engine_used == "kokoro-82m (af_sky)"
    assert res.master_wav_path.exists() and res.duration_sec > 2.0
    assert tracker.summary()["total_cost_usd"] == 0.0

    # Shorthand "sky" alias also resolves automatically to "af_sky"
    qg.settings["tts_config"]["kokoro_voice"] = "sky"
    kokoro_calls.clear()
    res2 = asyncio.run(
        engine.synthesize_master_narration(script=script, job_dir=tmp_path / "job_sky_alias")
    )
    assert all(v == "af_sky" for v, _, _ in kokoro_calls)
    assert res2.tts_engine_used == "kokoro-82m (af_sky)"


def test_gemini_free_tier_pool_exhaustion_triggers_task_specific_aivene_hybrid_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ALL 6 Gemini Free Tier models are tried first, then seamless task-specific Aivene Hybrid fallback activates."""
    import app.script_tts_engine as script_mod
    import app.vision_judge as vision_mod
    from app.aivene_client import (
        AiveneResponse,
        _AiveneUsageMetadata,
        extract_json_payload,
        is_aivene_configured,
    )
    from app.cost_tracker import JobCostTracker
    from app.quota_guard import AiveneFallbackRequired
    from app.script_tts_engine import ScriptTTSEngine

    # 1. Placeholder AIVENE_API_KEY must be treated as NOT configured
    monkeypatch.setenv("AIVENE_API_KEY", "your_aivene_api_key_here")
    assert is_aivene_configured() is False

    # 2. JSON extractor strips <think> tags and ```json fences cleanly
    assert extract_json_payload('<think>checking</think>\n```json\n{"clean_percentage": 88}\n```') == {
        "clean_percentage": 88
    }

    # 3. With a real AIVENE_API_KEY, exhausting ALL 6 Gemini Free Tier Vision + Script models activates Aivene Hybrid (NO auto-stop!)
    monkeypatch.setenv("AIVENE_API_KEY", "aiv_test_secret_key_123")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test_dummy_key")
    assert is_aivene_configured() is True

    db = DatabaseManager(tmp_path / "aivene_hybrid.db")
    db.initialize()
    cfg_path = _copy_settings(tmp_path)
    qg = QuotaGuard(db=db, config_path=cfg_path)

    vision_ids = [e.model_id for e in qg.pools["vision"]]
    script_ids = [e.model_id for e in qg.pools["script"]]
    assert len(vision_ids) == 6
    assert len(script_ids) == 6
    assert "gemini-3.1-flash-lite" in vision_ids and "gemini-3.8-flash" in vision_ids
    assert "gemini-3.5-flash" in script_ids and "gemini-3.7-flash" in script_ids

    for v_entry in qg.pools["vision"]:
        qg.record_failure("vision", v_entry.model_id, FakeAPIError(429, "Daily RPD quota exceeded per day"))
    for s_entry in qg.pools["script"]:
        qg.record_failure("script", s_entry.model_id, FakeAPIError(429, "Daily RPD quota exceeded per day"))

    # Must NOT auto-stop when Aivene fallback is available!
    assert qg.check_global_auto_stop() is None
    snap = qg.get_snapshot()
    assert snap["aivene_fallback"]["configured"] is True
    assert snap["aivene_fallback"]["active_pools"]["vision"] is True
    assert snap["aivene_fallback"]["active_pools"]["script"] is True

    with pytest.raises(AiveneFallbackRequired):
        asyncio.run(qg.execute_with_routing("vision", lambda _m: "unused"))
    with pytest.raises(AiveneFallbackRequired):
        asyncio.run(qg.execute_with_routing("script", lambda _m: "unused"))

    # 4. Task-specific Hybrid routing: bulk -> qwen3.7-flash, precision -> gemma-4-31b-it, script -> qwen3.7-flash
    aivene_invocations: list[tuple[str, bool]] = []

    def _fake_aivene_call(*, model_id: str, expect_json_array: bool = False, **_kwargs):
        aivene_invocations.append((model_id, expect_json_array))
        if expect_json_array:
            payload: Any = [{"label": "bird_head", "box_2d": [100, 200, 400, 500]}]
        elif "segments" in _kwargs.get("prompt", ""):
            payload = {
                "title": "Wild Kingfisher Dive",
                "thumbnail_hook": "Lightning Water Plunge",
                "video_hook": "Faster Than A Blink",
                "cta_overlay": "Like & Subscribe for Wild Birds",
                "description": "Wild kingfisher documentary. #Kingfisher #Birds #Wildlife #Nature #Shorts",
                "segments": [{"action_tag": tag, "text": f"Vivid wild line for {tag}."} for tag in ACTION_TAGS],
            }
        else:
            payload = {"tiles": [{"tile": 1, "clean": True, "has_bird": True, "has_bird_face": True}]}
        resp = AiveneResponse(
            text=json.dumps(payload),
            model_id=model_id,
            usage_metadata=_AiveneUsageMetadata(
                prompt_token_count=2000,
                cached_content_token_count=0,
                candidates_token_count=500,
            ),
            raw_json={},
        )
        return payload, resp, model_id

    monkeypatch.setattr(vision_mod, "call_aivene_json_sync", _fake_aivene_call)
    monkeypatch.setattr(script_mod, "call_aivene_json_sync", _fake_aivene_call)

    judge = VisionJudge(db=db, quota_guard=qg)
    tracker = JobCostTracker(pricing_config=qg.settings.get("api_pricing"))

    # Bulk Vision (Pre-Triage / Stage 1 / Stage 2 Scrub) -> aivene/qwen3.7-flash
    _, resp_bulk, mod_bulk = asyncio.run(
        judge._execute_vision_json(
            task_tier="bulk",
            prompt="audit tiles",
            image_bytes=b"\xff\xd8\xff",
            temperature=0.0,
            max_output_tokens=1024,
        )
    )
    assert mod_bulk == "aivene/qwen3.7-flash"
    c_bulk = tracker.record_response(stage="vision", model_id=mod_bulk, response=resp_bulk)
    assert abs(c_bulk.total_cost_usd - (2000 / 1e6 * 0.03 + 500 / 1e6 * 0.13)) < 1e-6

    # Precision Vision (box_2d Framing / Final Shot Gate) -> aivene/gemma-4-31b-it
    _, resp_prec, mod_prec = asyncio.run(
        judge._execute_vision_json(
            task_tier="precision",
            prompt="detect bird_head box_2d",
            image_bytes=b"\xff\xd8\xff",
            temperature=0.0,
            max_output_tokens=1024,
            expect_json_array=True,
        )
    )
    assert mod_prec == "aivene/gemma-4-31b-it"
    c_prec = tracker.record_response(stage="vision", model_id=mod_prec, response=resp_prec)
    assert abs(c_prec.total_cost_usd - (2000 / 1e6 * 0.20 + 500 / 1e6 * 0.40)) < 1e-6

    # Scriptwriter -> aivene/qwen3.7-flash
    script_eng = ScriptTTSEngine(db=db, quota_guard=qg)
    script_out = asyncio.run(
        script_eng.generate_script(
            {"common_name": "Common Kingfisher", "scientific_name": "Alcedo atthis", "category": "exotic"},
            cost_tracker=tracker,
        )
    )
    assert script_out.script_model_used == "aivene/qwen3.7-flash"
    assert len(script_out.segments) == 6
    assert aivene_invocations == [
        ("qwen3.7-flash", False),
        ("gemma-4-31b-it", True),
        ("qwen3.7-flash", False),
    ]


def test_strict_pure_bird_vocalization_species_gate_bgm_block_and_ai_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify non-singing birds (ducks/storks/seabirds/raptors), piano BGM, surf noise, and AI audio rejections."""
    import subprocess

    import numpy as np
    import soundfile as sf

    import app.vocalization_engine as vocal_mod
    from app import resolve_binary
    from app.video_renderer import VideoRenderer, build_final_ffmpeg_cmd
    from app.vision_judge import sanitize_vision_payload
    from app.vocalization_engine import (
        VocalizationAIAuditResult,
        analyze_bird_vocalization_audio,
        extract_and_verify_bird_vocalization,
        is_vocal_showcase_eligible_species,
    )

    # 1. Ornithological species gate strictly excludes ducks/waterfowl, storks/waders, seabirds, raptors & silent birds
    for blocked in (
        {"common_name": "Mandarin Duck", "scientific_name": "Aix galericulata", "category": "waterfowl"},
        {"common_name": "Snow Goose", "scientific_name": "Anser caerulescens", "category": "waterfowl"},
        {"common_name": "Common Loon", "scientific_name": "Gavia immer", "category": "waterfowl"},
        {"common_name": "White Stork", "scientific_name": "Ciconia ciconia", "category": "wader"},
        {"common_name": "Shoebill Stork", "scientific_name": "Balaeniceps rex", "category": "wader"},
        {"common_name": "Great Blue Heron", "scientific_name": "Ardea herodias", "category": "wader"},
        {"common_name": "Pied Avocet", "scientific_name": "Recurvirostra avosetta", "category": "wader"},
        {"common_name": "Eurasian Oystercatcher", "scientific_name": "Haematopus ostralegus", "category": "wader"},
        {"common_name": "Razorbill", "scientific_name": "Alca torda", "category": "seabird"},
        {"common_name": "Atlantic Puffin", "scientific_name": "Fratercula arctica", "category": "seabird"},
        {"common_name": "Andean Condor", "scientific_name": "Vultur gryphus", "category": "raptor"},
        {"common_name": "Bald Eagle", "scientific_name": "Haliaeetus leucocephalus", "category": "raptor"},
        {"common_name": "Common Raven", "scientific_name": "Corvus corax", "category": "songbird"},
        {"common_name": "Victoria Crowned Pigeon", "scientific_name": "Goura victoria", "category": "exotic"},
    ):
        assert is_vocal_showcase_eligible_species(blocked) is False, f"Expected blocked: {blocked}"

    for allowed in (
        {"common_name": "Common Nightingale", "scientific_name": "Luscinia megarhynchos", "category": "songbird"},
        {"common_name": "Eurasian Blue Tit", "scientific_name": "Cyanistes caeruleus", "category": "songbird"},
        {"common_name": "Superb Lyrebird", "scientific_name": "Menura novaehollandiae", "category": "songbird"},
        {"common_name": "Scarlet Macaw", "scientific_name": "Ara macao", "category": "parrot"},
        {"common_name": "Eurasian Hoopoe", "scientific_name": "Upupa epops", "category": "exotic"},
    ):
        assert is_vocal_showcase_eligible_species(allowed) is True, f"Expected eligible: {allowed}"

    # 2. Extended YouTube queries never ask for 'singing calling' on ducks/storks/seabirds/raptors
    q_duck = YouTubeScout.build_queries(
        {"common_name": "Mandarin Duck", "scientific_name": "Aix galericulata", "category": "waterfowl"},
        include_extended=True,
    )
    q_stork = YouTubeScout.build_queries(
        {"common_name": "White Stork", "scientific_name": "Ciconia ciconia", "category": "wader"},
        include_extended=True,
    )
    assert all("singing" not in q.lower() for q in q_duck)
    assert all("singing" not in q.lower() for q in q_stork)

    # 3. Vision payload sanitization strips singing_calling / has_bird_vocalization when allow_vocalization=False
    _, _, clips_stork = sanitize_vision_payload(
        {
            "is_ai_generated": False,
            "clean_percentage": 90,
            "reject_reasons": [],
            "usable_clips": [
                {
                    "start_sec": 5.0,
                    "end_sec": 20.0,
                    "action_tag": "social_courtship",
                    "visual_quality_score": 8.5,
                    "behaviors": ["singing_calling", "courtship_dance"],
                    "is_singing_clip": True,
                }
            ],
        },
        video_id="vidStork",
        video_url="https://youtube.com/watch?v=vidStork",
        video_duration=200.0,
        allow_vocalization=False,
    )
    assert len(clips_stork) == 1
    assert clips_stork[0].has_bird_vocalization is False
    assert "singing_calling" not in clips_stork[0].behavior_highlights
    assert "courtship_dance" in clips_stork[0].behavior_highlights

    # 4. Bioacoustic DSP gate rejects sustained low-mid piano/strings pad & continuous ocean-surf noise
    sr = 16000
    t4 = np.linspace(0.0, 4.4, int(sr * 4.4), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(77)
    piano_pad = (
        0.18 * np.sin(2 * np.pi * 440.0 * t4)
        + 0.14 * np.sin(2 * np.pi * 554.37 * t4)
        + 0.12 * np.sin(2 * np.pi * 659.25 * t4)
        + 0.08 * np.sin(2 * np.pi * 220.0 * t4)
    ) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.8 * t4))
    assert analyze_bird_vocalization_audio(piano_pad.astype(np.float32), sr).accepted is False

    # Continuous wall of high-frequency colony/surf sound (active_ratio ~1.0)
    surf_wall = 0.18 * np.sin(2 * np.pi * 2400.0 * t4) + 0.12 * rng.normal(0, 1, t4.size)
    assert analyze_bird_vocalization_audio(surf_wall.astype(np.float32), sr).accepted is False

    # 5. End-to-end extraction: blocks duck/stork immediately, blocks exotic without visible singing,
    #    and enforces fail-closed AI audio purity gate when quota_guard is present!
    ffmpeg_bin = resolve_binary("ffmpeg")
    if ffmpeg_bin:
        bird_wav = tmp_path / "pure_chirp.wav"
        t_clip = np.linspace(0.0, 8.0, int(sr * 8.0), endpoint=False, dtype=np.float32)
        env_c = ((np.sin(2 * np.pi * 1.4 * t_clip) > 0.25) & (np.sin(2 * np.pi * 5.0 * t_clip) > -0.2)).astype(np.float32)
        bird_8s = 0.28 * env_c * np.sin(2 * np.pi * 3200.0 * t_clip) + 0.004 * rng.normal(0, 1, t_clip.size)
        sf.write(str(bird_wav), bird_8s, sr, subtype="PCM_16")

        clip_mp4 = tmp_path / "song_clip.mp4"
        subprocess.run(
            [
                ffmpeg_bin, "-y",
                "-f", "lavfi", "-i", "smptebars=size=160x120:rate=10:duration=8",
                "-i", str(bird_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(clip_mp4),
            ],
            check=True,
            capture_output=True,
        )
        singing_clip = DownloadedClipSegment(
            clip_mp4, "vidS", "social_courtship", 9.5, 0.0, 7.8, 0.0, 7.8,
            behavior_highlights=("singing_calling",), has_bird_vocalization=True, has_audio_track=True,
        )
        silent_clip = DownloadedClipSegment(
            clip_mp4, "vidQ", "habitat_life", 8.5, 0.0, 7.8, 0.0, 7.8,
            behavior_highlights=(), has_bird_vocalization=False, has_audio_track=True,
        )

        # Duck & Stork MUST return None even with clean bird-chirp audio & has_bird_vocalization=True
        assert asyncio.run(
            extract_and_verify_bird_vocalization(
                species={"common_name": "Mandarin Duck", "scientific_name": "Aix galericulata", "category": "waterfowl"},
                cleaned_clips=[singing_clip],
                job_dir=tmp_path / "duck_job",
            )
        ) is None
        assert asyncio.run(
            extract_and_verify_bird_vocalization(
                species={"common_name": "White Stork", "scientific_name": "Ciconia ciconia", "category": "wader"},
                cleaned_clips=[singing_clip],
                job_dir=tmp_path / "stork_job",
            )
        ) is None

        # Exotic bird without visible singing MUST return None (prevents off-screen audio attachment)
        assert asyncio.run(
            extract_and_verify_bird_vocalization(
                species={"common_name": "Eurasian Hoopoe", "scientific_name": "Upupa epops", "category": "exotic"},
                cleaned_clips=[silent_clip],
                job_dir=tmp_path / "hoopoe_silent",
            )
        ) is None

        # AI audio purity gate rejects backsound music even if DSP passed
        async def _fake_ai_reject_music(**_kw):
            return VocalizationAIAuditResult(
                accepted=False,
                pure_bird_vocalization=False,
                has_music=True,
                has_human_speech=False,
                has_non_bird_noise=False,
                matches_target_species=False,
                confidence=0.98,
                what_you_hear="piano background music",
                model_used="gemini-3.5-flash-lite",
                reject_reason="music_or_backsound",
            )

        monkeypatch.setattr(vocal_mod, "audit_vocalization_audio_with_ai", _fake_ai_reject_music)
        assert asyncio.run(
            extract_and_verify_bird_vocalization(
                species={"common_name": "Common Nightingale", "scientific_name": "Luscinia megarhynchos", "category": "songbird"},
                cleaned_clips=[singing_clip],
                job_dir=tmp_path / "nightingale_music",
                quota_guard=object(),
            )
        ) is None

        # AI audio purity gate accepts pure verified songbird audio
        async def _fake_ai_accept_pure(**_kw):
            return VocalizationAIAuditResult(
                accepted=True,
                pure_bird_vocalization=True,
                has_music=False,
                has_human_speech=False,
                has_non_bird_noise=False,
                matches_target_species=True,
                confidence=0.97,
                what_you_hear="clear melodic nightingale song",
                model_used="gemini-3.5-flash-lite",
                reject_reason="",
            )

        monkeypatch.setattr(vocal_mod, "audit_vocalization_audio_with_ai", _fake_ai_accept_pure)
        ok_showcase = asyncio.run(
            extract_and_verify_bird_vocalization(
                species={"common_name": "Common Nightingale", "scientific_name": "Luscinia megarhynchos", "category": "songbird"},
                cleaned_clips=[singing_clip],
                job_dir=tmp_path / "nightingale_pure",
                quota_guard=object(),
            )
        )
        assert ok_showcase is not None
        assert ok_showcase.source_reason == "vision_singing_ai_verified"

    # 6. Studio ambience & studio music mute to 0.0 (100% digital silence) during pure bird call window
    db = DatabaseManager(tmp_path / "mute_check.db")
    db.initialize()
    renderer = VideoRenderer(db=db, target_resolution=(360, 640), fps=15, encoder_preference=["libx264"])
    cmd = build_final_ffmpeg_cmd(
        encoder=renderer.encoder,
        concat_list_path=tmp_path / "c.txt",
        master_wav_path=tmp_path / "m.wav",
        ambience_path=tmp_path / "a.wav",
        music_path=tmp_path / "bgm.wav",
        local_ass_name="sub.ass",
        duration_sec=20.0,
        fps=15,
        mp4_path=tmp_path / "out.mp4",
        vocal_start_sec=10.0,
        vocal_duration_sec=4.4,
    )
    cmd_str = " ".join(cmd)
    assert "if(between(t,10.000,14.400),0.0," in cmd_str
    assert ",0.10,1.0)" not in cmd_str
    assert ",0.03,1.0)" not in cmd_str


def test_dynamic_multi_action_anti_monotony_and_pretriage_negation_guard(tmp_path: Path) -> None:
    """Verify negated AI triage fix, 12s tripod cap, active-first downloads, dynamic shot pacing, and worker dynamism gate."""
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageDraw

    from app.species_manager import SpeciesManager
    from app.subtitle_engine import AlignedSegment
    from app.video_renderer import (
        DownloadedClipSegment,
        plan_visual_shots_with_reserve,
        pop_fresh_reserve_span,
    )
    from app.vision_judge import (
        AccumulationResult,
        EvaluatedCandidate,
        cap_monotonous_candidate_clips,
        is_frame_pair_static_or_ken_burns,
    )
    from app.worker import StudioWorker
    from app.youtube_scout import select_clips_for_download

    # 1. Pre-download triage NEVER blacklists authentic wild video whose reason says "without AI artifacts"
    tri = VisionJudge.parse_pretriage_payload(
        {
            "videos": [
                {
                    "video": 1,
                    "pass": True,
                    "is_ai_or_cgi": False,
                    "is_wrong_species_or_owl": False,
                    "is_static_or_text_heavy": False,
                    "reason": "Authentic real-camera wild footage of Pied Kingfisher without heavy text or AI artifacts.",
                },
                {
                    "video": 2,
                    "pass": False,
                    "is_ai_or_cgi": True,
                    "reason": "Waxy synthetic Sora AI bird video",
                },
            ]
        },
        ["goodVid1", "aiVid2"],
    )
    assert tri["goodVid1"].passed is True and tri["goodVid1"].is_ai_or_cgi is False
    assert tri["aiVid2"].passed is False and tri["aiVid2"].is_ai_or_cgi is True

    # 2. Monotonous 1-scene tripod video capped tightly to <= 12.5s (no longer allowed to supply 22-44s!)
    tripod_clips = [UsableClip("vTripod", "https://yt/vTripod", 240.0, 10.0, 210.0, "habitat_life", 8.5)]
    capped_tripod = cap_monotonous_candidate_clips(tripod_clips, distinct_scene_count=1, max_per_scene_sec=12.0)
    assert sum(c.duration for c in capped_tripod) <= 12.5

    # 3. select_clips_for_download prioritizes active behaviors and caps passive perching clips
    active_c = [
        UsableClip("vAct1", "https://yt/a1", 200.0, 0.0, 20.0, "foraging_ecology", 9.0, ("hunting_foraging",)),
        UsableClip("vAct2", "https://yt/a2", 200.0, 0.0, 20.0, "hook_behavior", 9.0, ("flight_soaring",)),
        UsableClip("vAct3", "https://yt/a3", 200.0, 0.0, 20.0, "social_courtship", 9.0, ("courtship_dance",)),
    ]
    idle_c = [
        UsableClip(f"vIdle{i}", f"https://yt/i{i}", 200.0, 0.0, 30.0, "habitat_life", 7.0, ())
        for i in range(4)
    ]
    dl_picked = select_clips_for_download([*idle_c, *active_c], max_total_sec=120.0)
    active_dur = sum(c.duration for c in dl_picked if c.behavior_highlights)
    idle_dur = sum(c.duration for c in dl_picked if not c.behavior_highlights)
    assert active_dur >= 58.0
    assert idle_dur <= 36.0  # <= ~25-30% of budget rather than filling all 60s remaining with perching

    # 4. Dynamic shot planner rotates scenes/videos/behaviors, avoids back-to-back idle, and uses snappy 2.8-4.2s cuts
    files = []
    for k in range(5):
        fp = tmp_path / f"dyn_{k}.mp4"
        fp.write_bytes(b"0")
        files.append(fp)

    dyn_clips = [
        DownloadedClipSegment(files[0], "vidFly", "hook_behavior", 9.2, 0.0, 22.0, 0.0, 22.0, ("flight_soaring",), False, False, 0),
        DownloadedClipSegment(files[1], "vidHunt", "foraging_ecology", 9.3, 0.0, 22.0, 0.0, 22.0, ("hunting_foraging",), False, False, 1),
        DownloadedClipSegment(files[2], "vidNest", "social_courtship", 9.1, 0.0, 22.0, 0.0, 22.0, ("feeding_chicks",), False, False, 2),
        DownloadedClipSegment(files[3], "vidDance", "social_courtship", 9.0, 0.0, 22.0, 0.0, 22.0, ("courtship_dance",), False, False, 3),
        DownloadedClipSegment(files[4], "vidPerch", "habitat_life", 7.0, 0.0, 40.0, 0.0, 40.0, (), False, False, 4),
    ]
    segs = [
        AlignedSegment("hook_behavior", "The bird hovers and dives.", 0.0, 8.0),
        AlignedSegment("habitat_life", "It lives along wild rivers.", 8.0, 16.0),
        AlignedSegment("physical_detail", "Sharp plumage and keen eyes.", 16.0, 24.0),
        AlignedSegment("social_courtship", "Mates dance and feed hungry chicks.", 24.0, 32.0),
        AlignedSegment("foraging_ecology", "It plunges to catch shimmering fish.", 32.0, 40.0),
        AlignedSegment("closing_shot", "Like and subscribe for wild birds.", 40.0, 48.0),
    ]
    planned, reserve = plan_visual_shots_with_reserve(segs, dyn_clips, scene_cuts_by_file={})
    assert len(planned) >= 11  # snappy 2.8-4.2s cuts across 48s
    used_behs = {b for p in planned for b in p.clip.behavior_highlights}
    assert len(used_behs) >= 4
    # Idle perching never dominates and never appears back-to-back
    for a, b in zip(planned, planned[1:]):
        assert not (not a.clip.behavior_highlights and not b.clip.behavior_highlights)
        assert (a.clip.video_id, a.clip.scene_cluster_id) != (b.clip.video_id, b.clip.scene_cluster_id)

    # pop_fresh_reserve_span prefers active behavior clips over idle perching
    pop_res = pop_fresh_reserve_span(
        list(reserve),
        3.5,
        avoid_scene_keys=[("vidPerch", 4)],
    )
    assert pop_res is not None and bool(pop_res[0].behavior_highlights)

    # 5. Localized small-bird motion against calm blue sky (p99 > 9) is NOT falsely rejected as frozen_still_photo
    sky_a = Image.new("RGB", (240, 240), (130, 185, 235))
    sky_b = Image.new("RGB", (240, 240), (130, 185, 235))
    ImageDraw.Draw(sky_a).ellipse([(100, 100), (124, 118)], fill=(25, 25, 25))
    ImageDraw.Draw(sky_b).ellipse([(116, 100), (140, 118)], fill=(25, 25, 25))
    pa, pb = tmp_path / "sky_a.jpg", tmp_path / "sky_b.jpg"
    sky_a.save(pa, quality=92)
    sky_b.save(pb, quality=92)
    assert is_frame_pair_static_or_ken_burns(pa, pb) == (False, "")

    # 6. Worker skips monotonous 1-behavior / 2-scene perching-only footage AND relaxes min duration to 45s on top-up!
    db = DatabaseManager(tmp_path / "dyn_worker.db")
    db.initialize()
    db.add_species_batch([("Pied Kingfisher", "Ceryle rudis", "exotic")])
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    sm = SpeciesManager(db, qg)
    species = sm.pick_next_species()
    assert species is not None
    judge = VisionJudge(db=db, quota_guard=qg)

    seen_min_durs: list[Optional[float]] = []

    class _BoringScout:
        async def scout_and_judge_species(self, *, min_source_duration_override=None, **_kw):
            seen_min_durs.append(min_source_duration_override)
            idx = len(seen_min_durs)
            vid = f"boring_{idx}"
            cand = EvaluatedCandidate(
                index=1,
                video_id=vid,
                video_url=f"https://yt/{vid}",
                title="Bird Sitting Still",
                duration_sec=200.0,
                grid_path=pa,
                grid_web_url="/temp/g.jpg",
                clean_percentage=90.0,
                usable_seconds=40.0,
                reject_reasons=[],
                usable_clips=[UsableClip(vid, f"https://yt/{vid}", 200.0, 0.0, 40.0, "habitat_life", 7.0)],
                verdict="accepted",
                vision_model_used="test",
                accepted=True,
                distinct_scene_count=1,
            )
            return AccumulationResult(True, 90.0, 40.0, [cand], [cand], ["test"], "ok")

        async def download_approved_sections(self, clips, job_dir, **_kw):
            vid = clips[0].video_id
            fp = Path(job_dir) / f"{vid}.mp4"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"0")
            # Only 1 scene cluster per video and ZERO active behaviors (100% passive perching)
            return [
                DownloadedClipSegment(fp, vid, "habitat_life", 7.0, 0.0, 35.0, 0.0, 35.0, (), False, False, 0)
            ]

    async def _keep_scrub(*, downloaded_clips, **_kw):
        return list(downloaded_clips)

    judge.scrub_downloaded_clips = _keep_scrub  # type: ignore[method-assign]

    worker = StudioWorker(
        db=db,
        quota_guard=qg,
        species_manager=SpeciesManager(db, qg),
        youtube_scout=_BoringScout(),  # type: ignore[arg-type]
        vision_judge=judge,
        script_tts_engine=SimpleNamespace(),  # type: ignore[arg-type]
        subtitle_engine=SimpleNamespace(),  # type: ignore[arg-type]
        video_renderer=SimpleNamespace(width=1080, height=1920, encoder=SimpleNamespace(badge="TEST", codec="libx264")),  # type: ignore[arg-type]
    )
    asyncio.run(worker._process_single_species(species))
    # Round 1 uses default 150s (None override), top-up rounds 2..4 unlock 45s action clips!
    assert seen_min_durs[0] is None
    assert len(seen_min_durs) == 4 and all(d == 45.0 for d in seen_min_durs[1:])
    conn = db._connect()
    try:
        row = conn.execute("SELECT status, error_note FROM species WHERE id = ?", (species["id"],)).fetchone()
        assert row["status"] == "skipped_low_footage"
        assert "distinct active behaviors" in str(row["error_note"])
    finally:
        conn.close()


def test_flexible_educational_script_blocks_phantom_dance_and_matches_visuals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify flexible 6-beat educational scriptwriter removes social_courtship bias and rewrites unseen 'dance' leaks."""
    import app.script_tts_engine as script_mod
    from app.aivene_client import AiveneResponse, _AiveneUsageMetadata
    from app.script_tts_engine import (
        STORY_ANGLES,
        ScriptTTSEngine,
        detect_unseen_dance_leak,
        is_courtship_dancing_species,
    )

    # 0. Species-level dancing gate: ONLY true courtship-dancing bird species are allowed to mention 'dance'!
    for dancer in (
        {"common_name": "Greater Bird-of-Paradise", "scientific_name": "Paradisaea apoda", "category": "exotic"},
        {"common_name": "Superb Lyrebird", "scientific_name": "Menura novaehollandiae", "category": "songbird"},
        {"common_name": "Red-capped Manakin", "scientific_name": "Ceratopipra mentalis", "category": "songbird"},
        {"common_name": "Satin Bowerbird", "scientific_name": "Ptilonorhynchus violaceus", "category": "songbird"},
        {"common_name": "Andean Cock-of-the-Rock", "scientific_name": "Rupicola peruvianus", "category": "exotic"},
        {"common_name": "Sandhill Crane", "scientific_name": "Antigone canadensis", "category": "wader"},
        {"common_name": "Blue-footed Booby", "scientific_name": "Sula nebouxii", "category": "seabird"},
        {"common_name": "Great Crested Grebe", "scientific_name": "Podiceps cristatus", "category": "waterfowl"},
        {"common_name": "Greater Flamingo", "scientific_name": "Phoenicopterus roseus", "category": "wader"},
        {"common_name": "Wandering Albatross", "scientific_name": "Diomedea exulans", "category": "seabird"},
    ):
        assert is_courtship_dancing_species(dancer) is True, f"Expected dancer: {dancer}"

    for non_dancer in (
        {"common_name": "Pied Kingfisher", "scientific_name": "Ceryle rudis", "category": "exotic"},
        {"common_name": "Australian King Parrot", "scientific_name": "Alisterus scapularis", "category": "parrot"},
        {"common_name": "Common Nightingale", "scientific_name": "Luscinia megarhynchos", "category": "songbird"},
        {"common_name": "European Goldfinch", "scientific_name": "Carduelis carduelis", "category": "songbird"},
        {"common_name": "Bald Eagle", "scientific_name": "Haliaeetus leucocephalus", "category": "raptor"},
        {"common_name": "Mandarin Duck", "scientific_name": "Aix galericulata", "category": "waterfowl"},
        {"common_name": "White Stork", "scientific_name": "Ciconia ciconia", "category": "wader"},
        {"common_name": "Atlantic Puffin", "scientific_name": "Fratercula arctica", "category": "seabird"},
    ):
        assert is_courtship_dancing_species(non_dancer) is False, f"Expected non-dancer: {non_dancer}"
        # Even if Vision mistakenly tagged courtship_dance on a non-dancer, dance leak is STILL blocked!
        assert detect_unseen_dance_leak(["The male dances proudly."], ["courtship_dance"], species=non_dancer) is True

    # Real dancing species WITH courtship_dance footage IS allowed to mention dancing!
    bop = {"common_name": "Greater Bird-of-Paradise", "scientific_name": "Paradisaea apoda", "category": "exotic"}
    assert detect_unseen_dance_leak(["The male dances on a high branch."], ["courtship_dance"], species=bop) is False
    # Real dancing species WITHOUT courtship_dance footage stays grounded to visible footage!
    assert detect_unseen_dance_leak(["The male dances on a high branch."], ["flight_soaring"], species=bop) is True

    db = DatabaseManager(tmp_path / "flex_script.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    eng = ScriptTTSEngine(db=db, quota_guard=qg)

    assert len(STORY_ANGLES) >= 5
    # Rotating educational angles never repeat back-to-back
    angles = [eng._pick_story_angle()[0] for _ in range(8)]
    for a, b in zip(angles, angles[1:]):
        assert a != b

    sp = {"common_name": "Pied Kingfisher", "scientific_name": "Ceryle rudis", "category": "exotic"}

    # 1. When courtship_dance is NOT in captured footage, prompt hides 'social_courtship' slot & explicitly bans 'dance'
    p_no_dance = eng._build_script_prompt(
        sp,
        hook_archetype=("shocking_stat", "Open with a striking fact."),
        cta_angle=("wonder_invite", "Invite like & subscribe."),
        target_duration_sec=60.0,
        available_behaviors=("flight_soaring", "hunting_foraging"),
        visual_scene_brief="5 distinct wild camera scenes: flying/soaring (22s), hunting/foraging (28s)",
    )
    assert "social_courtship" not in p_no_dance
    assert '"beat": 4' in p_no_dance
    assert "NEVER use the words 'dance'" in p_no_dance
    assert "hunting/foraging (28s)" in p_no_dance

    # 2. detect_unseen_dance_leak catches phantom dance unless courtship_dance is actually present
    assert detect_unseen_dance_leak(["The male dances proudly near the reeds."], ["flight_soaring"]) is True
    assert detect_unseen_dance_leak(["The male dances proudly near the reeds."], ["courtship_dance"]) is False
    assert detect_unseen_dance_leak(["Its specialized eyes adjust instantly for water refraction."], ["flight_soaring"]) is False

    # 3. Auto-rewrite guard: if draft 1 leaks 'dances', generate_script() rewrites automatically & returns 0 'dance'
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("AIVENE_API_KEY", "test-key-123")
    calls: list[str] = []

    def _fake_llm(*, prompt: str, **_kw):
        calls.append(prompt)
        if len(calls) == 1:
            # Draft 1 mistakenly includes phantom 'dances' on beat 4
            out = {
                "title": "How the Pied Kingfisher Hovers",
                "thumbnail_hook": "Hovers Without Any Wind",
                "video_hook": "Master of Mid-Air Hovering",
                "cta_overlay": "Like & Subscribe for Wild Birds",
                "description": "Wild pied kingfisher biology. #PiedKingfisher #Birds #Wildlife #Nature #Shorts",
                "segments": [
                    {"beat": 1, "text": "Suspended in empty air, a pied kingfisher tracks fish far below the surface."},
                    {"beat": 2, "text": "Unlike smaller kingfishers, it hunts far from branches by flapping steadily in place."},
                    {"beat": 3, "text": "Its polarized vision cuts through surface glare so hidden prey cannot escape."},
                    {"beat": 4, "text": "Near the river reeds, the male dances wildly to impress a watching mate."},
                    {"beat": 5, "text": "Folding both wings tight, it plunges straight down and grabs a small fish."},
                    {"beat": 6, "text": "Tap like if this aerial hunter amazed you, and subscribe for more wild birds."},
                ],
            }
        else:
            assert "CRITICAL CORRECTION REQUIRED" in prompt
            out = {
                "title": "How the Pied Kingfisher Hovers",
                "thumbnail_hook": "Hovers Without Any Wind",
                "video_hook": "Master of Mid-Air Hovering",
                "cta_overlay": "Like & Subscribe for Wild Birds",
                "description": "Wild pied kingfisher biology. #PiedKingfisher #Birds #Wildlife #Nature #Shorts",
                "segments": [
                    {"beat": 1, "text": "Suspended in empty air, a pied kingfisher tracks fish far below the surface."},
                    {"beat": 2, "text": "Unlike smaller kingfishers, it hunts far from branches by flapping steadily in place."},
                    {"beat": 3, "text": "Its polarized vision cuts through surface glare so hidden prey cannot escape."},
                    {"beat": 4, "text": "Adults even recruit grown offspring as helpers to feed hungry chicks inside riverside burrows."},
                    {"beat": 5, "text": "Folding both wings tight, it plunges straight down and grabs a small fish."},
                    {"beat": 6, "text": "Tap like if this aerial hunter amazed you, and subscribe for more wild birds."},
                ],
            }
        resp = AiveneResponse(
            text=json.dumps(out),
            model_id="qwen3.7-flash",
            usage_metadata=_AiveneUsageMetadata(1000, 0, 200),
            raw_json={},
        )
        return out, resp, "qwen3.7-flash"

    monkeypatch.setattr(script_mod, "call_aivene_json_sync", _fake_llm)
    result = asyncio.run(
        eng.generate_script(
            sp,
            target_duration_sec=58.0,
            available_behaviors=("flight_soaring", "hunting_foraging"),
            visual_scene_brief="5 scenes: flying/soaring (20s), hunting/foraging (26s)",
        )
    )
    assert len(calls) == 2
    assert len(result.segments) == 6
    assert [s.action_tag for s in result.segments] == list(ACTION_TAGS)
    assert detect_unseen_dance_leak([s.text for s in result.segments], ["flight_soaring", "hunting_foraging"]) is False
    assert "helpers" in result.segments[3].text


def test_worker_auto_expands_species_queue_when_pending_reaches_zero(tmp_path: Path) -> None:
    """Verify batch loop automatically expands wild bird species pool instead of stopping when pending hits 0."""
    from types import SimpleNamespace

    from app.species_manager import SpeciesManager
    from app.worker import StudioWorker

    db = DatabaseManager(tmp_path / "auto_expand.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    sm = SpeciesManager(db=db, quota_guard=qg)

    expand_calls: list[int] = []
    processed_names: list[str] = []

    async def _fake_expand(*, batch_size: int = 120, cancel_event=None):
        expand_calls.append(batch_size)
        added = db.add_species_batch(
            [
                ("Blue-winged Kookaburra", "Dacelo leachii", "exotic"),
                ("Scarlet Tanager", "Piranga olivacea", "songbird"),
            ]
        )
        return {"added": added, "parsed": 2, "total": db.get_species_count(), "model_used": "test-expand"}

    sm.expand_species_pool = _fake_expand  # type: ignore[method-assign]

    worker = StudioWorker(
        db=db,
        quota_guard=qg,
        species_manager=sm,
        youtube_scout=SimpleNamespace(),  # type: ignore[arg-type]
        vision_judge=VisionJudge(db=db, quota_guard=qg),
        script_tts_engine=SimpleNamespace(),  # type: ignore[arg-type]
        subtitle_engine=SimpleNamespace(),  # type: ignore[arg-type]
        video_renderer=SimpleNamespace(width=1080, height=1920, encoder=SimpleNamespace(badge="TEST", codec="libx264")),  # type: ignore[arg-type]
    )

    async def _fake_process(sp: dict[str, Any]) -> None:
        processed_names.append(sp["common_name"])
        db.mark_species_completed(sp["id"], tmp_path / f"out_{sp['id']}")
        worker._stop_after_current_flag = True

    worker._process_single_species = _fake_process  # type: ignore[method-assign]
    # DB starts with 0 pending species; _batch_loop MUST auto-expand and process the newly added bird!
    asyncio.run(worker._batch_loop())

    assert expand_calls == [120]
    assert len(processed_names) == 1
    assert db.get_kpis()["pending_species"] == 1

    # Verify ultra-rare / critically endangered / cryptic nocturnal birds are filtered out in favor of well-filmed species
    from data.seed_species import build_expansion_prompt, is_cryptic_or_ultra_rare, sanitize_species_batch

    assert is_cryptic_or_ultra_rare("Helmeted Hornbill", "Rhinoplax vigil") is True
    assert is_cryptic_or_ultra_rare("Baer's Pochard", "Aythya baeri") is True
    assert is_cryptic_or_ultra_rare("Javan Frogmouth", "Batrachostomus javensis") is True
    assert is_cryptic_or_ultra_rare("Christmas Frigatebird", "Fregata andrewsi") is True
    assert is_cryptic_or_ultra_rare("African Fish Eagle", "Haliaeetus vocifer") is False
    assert is_cryptic_or_ultra_rare("Cedar Waxwing", "Bombycilla cedrorum") is False

    filtered = sanitize_species_batch(
        [
            {"common_name": "Helmeted Hornbill", "scientific_name": "Rhinoplax vigil", "category": "exotic"},
            {"common_name": "Javan Frogmouth", "scientific_name": "Batrachostomus javensis", "category": "exotic"},
            {"common_name": "Baer's Pochard", "scientific_name": "Aythya baeri", "category": "waterfowl"},
            {"common_name": "African Fish Eagle", "scientific_name": "Haliaeetus vocifer", "category": "raptor"},
            {"common_name": "Cedar Waxwing", "scientific_name": "Bombycilla cedrorum", "category": "songbird"},
        ]
    )
    assert [r[0] for r in filtered] == ["African Fish Eagle", "Cedar Waxwing"]
    exp_prompt = build_expansion_prompt(["Harpy Eagle"])
    assert "STRICTLY FORBID RARE, VERY RARE, CRITICALLY ENDANGERED" in exp_prompt
    assert "ABUNDANT IN 4K YOUTUBE WILDLIFE FOOTAGE" in exp_prompt










def test_speed_fastfail_query_exhaustion_precision_scrub_and_relaxed_gates(tmp_path: Path) -> None:
    """Verify duplicate-query exhaustion, unusable-stream memory, precision-tier scrub and recalibrated gates."""
    import inspect

    from app.vision_judge import AccumulationResult

    db = DatabaseManager(tmp_path / "speed.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    judge = VisionJudge(db=db, quota_guard=qg)
    assert judge.min_verified_clean_sec == 50.0
    assert judge.max_single_scene_sec == 16.0
    assert AccumulationResult(False, 0.0, 0.0).queries_exhausted is False

    # Scrub audits run on the precision tier (gemma-4-31b-it fallback) instead of over-strict bulk qwen
    assert 'task_tier="precision"' in inspect.getsource(VisionJudge.scrub_downloaded_clips)

    # Softened prompt: small distant birds count and AI flag needs a concrete artifact
    prompt = judge._build_tile_audit_prompt({"common_name": "Whimbrel", "scientific_name": "Numenius phaeopus", "category": "wader"}, 4)
    assert "small or distant birds count" in prompt
    assert "concrete artifact" in prompt

    # Scout returns immediately (no repeat searches) once every query has been tried
    scout = YouTubeScout(db=db)
    species = {"id": 1, "common_name": "Terek Sandpiper", "scientific_name": "Xenus cinereus", "category": "wader"}
    tried = set(YouTubeScout.build_queries(species, include_extended=True))
    tried |= {"Terek Sandpiper bird wildlife footage 4k", "Xenus cinereus wild bird footage"}
    res = asyncio.run(
        scout.scout_and_judge_species(
            species=species, job_id="j", job_dir=tmp_path, vision_judge=judge,
            prior_queries=tried, include_extended_queries=True,
        )
    )
    assert res.queries_exhausted is True and res.passed is False

    # Sibling-species $0 title filter catches wrong sandpipers, boobies, and tropicbirds before AI pre-triage
    assert YouTubeScout.is_title_species_relevant("Terek Sandpiper Foraging on Mudflat 4K", species) is True
    assert YouTubeScout.is_title_species_relevant("Common Sandpiper Wildlife Footage 4K", species) is False
    assert YouTubeScout.is_title_species_relevant("Spotted Sandpiper Foraging at the Coast", species) is False
    rt_trop = {"common_name": "Red-tailed Tropicbird", "scientific_name": "Phaethon rubricauda", "category": "seabird"}
    assert YouTubeScout.is_title_species_relevant("White-tailed Tropicbird Fledges Midway", rt_trop) is False
    br_booby = {"common_name": "Brown Booby", "scientific_name": "Sula leucogaster", "category": "seabird"}
    assert YouTubeScout.is_title_species_relevant("The Blue-Footed Booby Dance 4K", br_booby) is False
    bw_kite = {"common_name": "Black-winged Kite", "scientific_name": "Elanus caeruleus", "category": "raptor"}
    assert YouTubeScout.is_title_species_relevant("Black Kite, Call & Foraging", bw_kite) is False
    assert YouTubeScout.is_title_species_relevant("Black-winged Kite Hovering in Wild 4K", bw_kite) is True
    bc_kf = {"common_name": "Black-capped Kingfisher", "scientific_name": "Halcyon pileata", "category": "exotic"}
    assert YouTubeScout.is_title_species_relevant("Beautiful Javan KINGFISHER - Halcyon cyanoventris", bc_kf) is False
    assert YouTubeScout.is_title_species_relevant("Halcyon pileata hunting crabs", bc_kf) is True
    ag_star = {"common_name": "Asian Glossy Starling", "scientific_name": "Aplonis panayensis", "category": "songbird"}
    assert YouTubeScout.is_title_species_relevant("Cape Glossy Starling singing", ag_star) is False

    # 1-scene clean 4K video capped to max_single_scene_sec (16.0s) MUST still be retained as a contributor (never discarded!)
    capped_cand = EvaluatedCandidate(
        index=1,
        video_id="9zZXztlrwjM",
        video_url="https://youtube.com/watch?v=9zZXztlrwjM",
        title="GOLDENEYE Ducks UK - Bucephala clangula",
        duration_sec=262.0,
        grid_path=tmp_path / "g.jpg",
        grid_web_url="/temp/g.jpg",
        clean_percentage=96.0,
        usable_seconds=16.0,
        reject_reasons=[],
        usable_clips=[UsableClip("9zZXztlrwjM", "u", 262.0, 10.0, 26.0, "habitat_life", 9.2)],
        verdict="partial_used",
        vision_model_used="gemini-3.1-flash-lite",
        distinct_scene_count=1,
    )
    acc_capped = judge.evaluate_accumulation([capped_cand])
    assert len(acc_capped.accepted_candidates) == 1 and acc_capped.total_usable_seconds == 16.0

    # Paranoid clean=false rescue: 0 defect flags & empty/benign reason -> clean=True; real defect reason -> clean=False
    rescued = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {
                    "tile": 1, "clean": False, "is_ai_or_cgi": False, "has_human": False,
                    "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True,
                    "face_cropped": False, "reason": "",
                },
                {
                    "tile": 2, "clean": False, "is_ai_or_cgi": False, "has_human": False,
                    "has_text_or_graphic": False, "has_bird": True, "has_bird_face": True,
                    "face_cropped": False, "reason": "heavy motion blur",
                },
            ]
        },
        tile_count=2,
    )
    assert rescued[0].clean is True
    assert rescued[1].clean is False

    # Escalating 503 overload cooldown: 1st 503 -> ~20s, 2nd consecutive 503 -> ~90s, resets on record_success
    t_a = time.monotonic()
    qg.record_failure("vision", "gemini-3.1-flash-lite", FakeAPIError(503, "Overloaded"))
    st31 = qg.model_states["gemini-3.1-flash-lite"]
    assert 15.0 <= (st31.cooldown_until - t_a) <= 22.0
    st31.status = STATUS_ACTIVE
    t_b = time.monotonic()
    qg.record_failure("vision", "gemini-3.1-flash-lite", FakeAPIError(503, "Overloaded again"))
    assert 85.0 <= (st31.cooldown_until - t_b) <= 95.0
    qg.record_success("gemini-3.1-flash-lite")
    assert st31.consecutive_503s == 0


def test_json_decode_error_fails_over_across_pool_and_aivene_without_exhausting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify repeated truncated/malformed JSON fails over to next Gemini model or single-call Aivene instead of crashing."""
    from types import SimpleNamespace
    import app.vision_judge as vj_mod
    from app.aivene_client import extract_json_payload
    from app.quota_guard import STATUS_COOLDOWN

    # 1. Resilient JSON parser tolerates trailing commas & markdown fences while still rejecting truncated JSON
    assert extract_json_payload('```json\n{"tiles": [{"tile": 1, "clean": true,},],}\n```') == {
        "tiles": [{"tile": 1, "clean": True}]
    }

    db = DatabaseManager(tmp_path / "json_failover.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    # Speed up retry delay inside unit test
    async def _fast_sleep(_sec: float, _ev: Any = None) -> None:
        return None
    monkeypatch.setattr(qg, "_interruptible_sleep", _fast_sleep)

    # 2. First Gemini model returns truncated JSON twice -> automatically fails over to 2nd Gemini model!
    seen_models: list[str] = []

    def _broken_first_good_second(model_id: str) -> dict[str, Any]:
        seen_models.append(model_id)
        if model_id == "gemini-3.1-flash-lite":
            return extract_json_payload('{"tiles": [{"tile": 1, "reason": "truncated mid-str')
        return {"ok": True, "by": model_id}

    res, used = asyncio.run(qg.execute_with_routing("vision", _broken_first_good_second))
    assert used == "gemini-3.5-flash-lite"
    assert res == {"ok": True, "by": "gemini-3.5-flash-lite"}
    assert seen_models == ["gemini-3.1-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    # Failed model got brief cooldown (NOT permanent EXHAUSTED!)
    assert qg.model_states["gemini-3.1-flash-lite"].status == STATUS_COOLDOWN

    # 3. If ALL Gemini models return truncated JSON on a single call while Aivene is configured:
    #    _execute_vision_json bumps max_output_tokens on retries, fails over cleanly to Aivene for THIS call,
    #    and leaves aivene_fallback_pools["vision"] False (Gemini not permanently daily-exhausted!).
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("AIVENE_API_KEY", "fake-aivene-key")
    qg2 = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    monkeypatch.setattr(qg2, "_interruptible_sleep", _fast_sleep)
    judge = VisionJudge(db=db, quota_guard=qg2)

    seen_budgets: list[int] = []
    aivene_calls: list[str] = []

    def _always_truncated_gemini(_client: Any, *, max_output_tokens: int, **_kw: Any) -> Any:
        seen_budgets.append(max_output_tokens)
        return SimpleNamespace(text='{"tiles": [{"tile": 1, "clean": tr')

    def _good_aivene(*, model_id: str, **_kw: Any) -> tuple[Any, Any, str]:
        aivene_calls.append(model_id)
        return {"tiles": [{"tile": 1, "clean": True}]}, SimpleNamespace(usage_metadata=None), model_id

    monkeypatch.setattr(vj_mod, "_generate_json_with_budget", _always_truncated_gemini)
    monkeypatch.setattr(vj_mod, "call_aivene_json_sync", _good_aivene)

    payload, _resp, model_used = asyncio.run(
        judge._execute_vision_json(
            task_tier="precision",
            prompt="audit tiles",
            image_bytes=b"fakejpg",
            temperature=0.0,
            max_output_tokens=1200,
        )
    )
    assert payload == {"tiles": [{"tile": 1, "clean": True}]}
    assert model_used == "aivene/gemma-4-31b-it"
    assert aivene_calls == ["gemma-4-31b-it"]
    assert seen_budgets[0] == 1200 and seen_budgets[1] >= 4096
    assert qg2.aivene_fallback_pools["vision"] is False


def test_stop_after_current_waits_for_completed_output_before_halting(tmp_path: Path) -> None:
    """Verify STOP AFTER CURRENT never stops on a skipped/aborted/failed species — only after 1 real output video finishes."""
    import inspect
    from types import SimpleNamespace

    from app.worker import STATE_IDLE, STATE_STOPPING_AFTER_CURRENT, StudioWorker

    db = DatabaseManager(tmp_path / "stop_after_output.db")
    db.initialize()
    db.add_species_batch(
        [
            ("Mallard", "Anas platyrhynchos", "waterfowl"),
            ("Peregrine Falcon", "Falco peregrinus", "raptor"),
            ("Common Kingfisher", "Alcedo atthis", "exotic"),
            ("Atlantic Puffin", "Fratercula arctica", "seabird"),
        ]
    )
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    worker = StudioWorker(
        db=db,
        quota_guard=qg,
        species_manager=SpeciesManager(db, qg),
        youtube_scout=SimpleNamespace(),  # type: ignore[arg-type]
        vision_judge=VisionJudge(db=db, quota_guard=qg),
        script_tts_engine=SimpleNamespace(),  # type: ignore[arg-type]
        subtitle_engine=SimpleNamespace(),  # type: ignore[arg-type]
        video_renderer=SimpleNamespace(width=1080, height=1920, encoder=SimpleNamespace(badge="TEST", codec="libx264")),  # type: ignore[arg-type]
    )

    attempted: list[str] = []
    states_after_each: list[str] = []

    async def _fake_process(sp: dict[str, Any]) -> bool:
        attempted.append(sp["common_name"])
        idx = len(attempted)
        if idx == 1:
            # Operator clicks STOP AFTER CURRENT during species #1, which then aborts/skips with NO video output!
            worker._stop_after_current_flag = True
            worker.state = STATE_STOPPING_AFTER_CURRENT
            db.mark_species_skipped(sp["id"], "Aborted render without output")
            return False
        if idx == 2:
            # Species #2 fails unexpectedly (still NO video output -> must keep going!)
            states_after_each.append(worker.state)
            raise RuntimeError("transient test failure without output")
        if idx == 3:
            # Species #3 delivers a completed video output -> MUST halt cleanly right after!
            states_after_each.append(worker.state)
            db.mark_species_completed(sp["id"], tmp_path / "delivered_out")
            return True
        return True

    worker._process_single_species = _fake_process  # type: ignore[method-assign]
    asyncio.run(worker._batch_loop())

    # Must NOT have stopped after skipped #1 or failed #2; must halt cleanly right after delivered #3 (never touching #4!)
    assert len(attempted) == 3
    assert states_after_each == [STATE_STOPPING_AFTER_CURRENT, STATE_STOPPING_AFTER_CURRENT]
    assert worker.state == STATE_IDLE
    assert worker._stop_after_current_flag is False
    assert "berhasil selesai" in worker.banner_message

    # Verify render rescue unlocks 45s action clips, disables 16s scene cap, and accepts >= 6.0s clean rescue footage
    worker_src = inspect.getsource(StudioWorker._process_single_species)
    assert "disable_scene_cap=True" in worker_src
    assert "rescue_dur >= 6.0" in worker_src


def test_multi_theme_profiles_seeding_routing_filters_prompts_and_api(tmp_path: Path) -> None:
    """Verify all 7 nature/wildlife themes + Auto-Mix end-to-end across DB, Scout, Vision, Audio, Script, and FastAPI."""
    from fastapi.testclient import TestClient

    from app.clipper_director import build_behavior_queries
    from app.main import app
    from app.script_tts_engine import ScriptTTSEngine, is_courtship_dancing_species
    from app.themes import (
        CONCRETE_THEMES,
        THEME_ALL,
        THEME_BIRDS,
        THEME_EARTH_WONDERS,
        THEME_FLORA_FUNGI,
        THEME_INSECTS,
        THEME_MAMMALS,
        THEME_MARINE,
        THEME_REPTILES,
        THEME_PROFILES,
        build_theme_expansion_prompt,
        list_theme_metadata,
        sanitize_theme_expansion_batch,
    )
    from app.vision_judge import is_frame_pair_static_or_ken_burns
    from app.vocalization_engine import _build_audio_purity_prompt, is_vocal_showcase_eligible_species

    # 1. Registry & seed uniqueness across all 7 themes + 'all'
    meta = list_theme_metadata()
    assert len(CONCRETE_THEMES) == 7
    assert len(meta) == 8 and meta[-1]["id"] == THEME_ALL
    all_common: set[str] = set()
    all_sci: set[str] = set()
    for tid in CONCRETE_THEMES:
        if tid == THEME_BIRDS:
            continue
        prof = THEME_PROFILES[tid]
        assert len(prof.seed_subjects) >= 25, f"Theme {tid} has too few curated seeds"
        for common, sci, cat in prof.seed_subjects:
            assert cat in prof.categories
            assert common.lower() not in all_common, f"Duplicate seed common_name: {common}"
            assert sci.lower() not in all_sci, f"Duplicate seed scientific_name: {sci}"
            all_common.add(common.lower())
            all_sci.add(sci.lower())

    # 2. DB seeding, migration isolation, per-theme claiming, and 'all' theme rotation
    db = DatabaseManager(tmp_path / "multitheme.db")
    db.initialize()
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    sm = SpeciesManager(db, qg)
    sm.ensure_seeded()
    counts = db.get_theme_counts()
    for tid in CONCRETE_THEMES:
        assert counts[tid]["pending"] >= 25, f"Expected >= 25 pending for {tid}, got {counts[tid]}"

    qg.set_active_theme(THEME_MARINE)
    m1 = sm.pick_next_species()
    m2 = sm.pick_next_species()
    assert m1 is not None and m2 is not None
    assert m1["theme"] == THEME_MARINE and m2["theme"] == THEME_MARINE
    assert m1["category"] != m2["category"]

    qg.set_active_theme(THEME_FLORA_FUNGI)
    f1 = sm.pick_next_species()
    assert f1 is not None and f1["theme"] == THEME_FLORA_FUNGI

    qg.set_active_theme(THEME_ALL)
    mix1 = sm.pick_next_species()
    mix2 = sm.pick_next_species()
    assert mix1 is not None and mix2 is not None
    assert mix1["theme"] != mix2["theme"]

    # Theme expansion prompt & sanitizer
    exp_prompt = build_theme_expansion_prompt(THEME_FLORA_FUNGI, ["Venus Flytrap"], batch_size=10)
    assert "TIME-LAPSE" in exp_prompt
    san = sanitize_theme_expansion_batch(
        THEME_MARINE,
        [
            {"common_name": "Whale Shark", "scientific_name": "Rhincodon typus", "category": "reef_predator"},
            {"common_name": "Whale Shark", "scientific_name": "Rhincodon typus", "category": "reef_predator"},
            {"common_name": "Blue Whale", "scientific_name": "Balaenoptera musculus", "category": "bad_cat"},
        ],
    )
    assert len(san) == 2 and san[1][2] == THEME_PROFILES[THEME_MARINE].categories[0]

    # 3. YouTubeScout theme-aware title filters, relevance & queries
    shark = {"common_name": "Great White Shark", "scientific_name": "Carcharodon carcharias", "category": "reef_predator", "theme": THEME_MARINE}
    spider = {"common_name": "Peacock Jumping Spider", "scientific_name": "Maratus volans", "category": "spider_arachnid", "theme": THEME_INSECTS}
    flytrap = {"common_name": "Venus Flytrap", "scientific_name": "Dionaea muscipula", "category": "carnivorous_plant", "theme": THEME_FLORA_FUNGI}
    lava = {"common_name": "Kilauea Active Lava Flow", "scientific_name": "Hawaii Volcanoes", "category": "volcano_lava", "theme": THEME_EARTH_WONDERS}

    assert YouTubeScout.is_title_allowed("Great White Shark Breaching 4K", theme=THEME_MARINE) is True
    assert YouTubeScout.is_title_allowed("Great White Shark in Giant Aquarium Tank", theme=THEME_MARINE) is False
    assert YouTubeScout.is_title_allowed("Snow Leopard at City Zoo", theme=THEME_MAMMALS) is False
    assert YouTubeScout.is_title_allowed("Panther Chameleon Terrarium Setup", theme=THEME_REPTILES) is False
    assert YouTubeScout.is_title_allowed("Venus Flytrap Houseplant Repotting Guide", theme=THEME_FLORA_FUNGI) is False
    assert YouTubeScout.is_title_allowed("Kilauea Hawaii Travel Vlog My Trip", theme=THEME_EARTH_WONDERS) is False

    assert YouTubeScout.is_title_species_relevant("Great White Shark Hunting Seals 4K", shark) is True
    assert YouTubeScout.is_title_species_relevant("Peacock Jumping Spider Courtship 4K", spider) is True
    assert YouTubeScout.is_title_species_relevant("Venus Flytrap Time Lapse Trapping Fly", flytrap) is True
    assert any("underwater" in q.lower() for q in YouTubeScout.build_queries(shark))
    assert any("time lapse" in q.lower() for q in YouTubeScout.build_queries(flytrap))
    assert any("macro" in q.lower() for q in YouTubeScout.build_queries(spider))
    assert any("4k" in q.lower() for q in build_behavior_queries(flytrap, ["hunting_foraging", "unique_behavior"]))

    # 4. VisionJudge theme-adapted prompts & timelapse_friendly static detector
    judge = VisionJudge(db=db, quota_guard=qg)
    p_marine = judge._build_vision_prompt(shark, "Great White Shark 4K", 200.0, [10.0, 20.0])
    assert "Aquarium glass tanks" in p_marine
    p_flora_tile = judge._build_tile_audit_prompt(flytrap, 4)
    assert "carnivorous trap" in p_flora_tile

    # Frozen photo still blocked in timelapse_friendly, while subtle blooming change passes timelapse_friendly
    img_a = Image.new("RGB", (240, 240), (30, 80, 40))
    ImageDraw.Draw(img_a).ellipse([(90, 90), (150, 150)], fill=(180, 40, 60))
    img_b = Image.new("RGB", (240, 240), (30, 80, 40))
    ImageDraw.Draw(img_b).ellipse([(86, 86), (154, 154)], fill=(188, 46, 66))
    pa, pb, pa2 = tmp_path / "fl_a.jpg", tmp_path / "fl_b.jpg", tmp_path / "fl_a2.jpg"
    img_a.save(pa, quality=95)
    img_a.save(pa2, quality=95)
    img_b.save(pb, quality=95)
    assert is_frame_pair_static_or_ken_burns(pa, pa2, motion_mode="timelapse_friendly")[0] is True
    assert is_frame_pair_static_or_ken_burns(pa, pb, motion_mode="timelapse_friendly")[0] is False

    # 5. Vocalization gate & Scriptwriter theme adaptation
    whale = {"common_name": "Humpback Whale", "scientific_name": "Megaptera novaeangliae", "category": "marine_mammal", "theme": THEME_MARINE}
    octopus = {"common_name": "Mimic Octopus", "scientific_name": "Thaumoctopus mimicus", "category": "cephalopod", "theme": THEME_MARINE}
    wolf = {"common_name": "Gray Wolf", "scientific_name": "Canis lupus", "category": "canid", "theme": THEME_MAMMALS}
    frog = {"common_name": "Red-eyed Tree Frog", "scientific_name": "Agalychnis callidryas", "category": "frog_amphibian", "theme": THEME_REPTILES}
    chameleon = {"common_name": "Panther Chameleon", "scientific_name": "Furcifer pardalis", "category": "lizard_chameleon", "theme": THEME_REPTILES}

    assert is_vocal_showcase_eligible_species(flytrap) is False
    assert is_vocal_showcase_eligible_species(octopus) is False
    assert is_vocal_showcase_eligible_species(chameleon) is False
    assert is_vocal_showcase_eligible_species(whale) is True
    assert is_vocal_showcase_eligible_species(wolf) is True
    assert is_vocal_showcase_eligible_species(frog) is True
    assert is_vocal_showcase_eligible_species(lava) is True
    assert "geological/environmental sound" in _build_audio_purity_prompt(lava)

    assert is_courtship_dancing_species(spider) is True
    assert is_courtship_dancing_species(shark) is False
    assert is_courtship_dancing_species(flytrap) is False
    assert is_courtship_dancing_species(lava) is False

    script_eng = ScriptTTSEngine(db=db, quota_guard=qg)
    p_script_lava = script_eng._build_script_prompt(
        lava,
        hook_archetype=("shocking_stat", "Open strong."),
        cta_angle=("nature_marvel", "Like & subscribe."),
        target_duration_sec=60.0,
    )
    assert "geologist" in p_script_lava.lower()
    assert "#EarthWonders" in p_script_lava

    # 6. FastAPI /api/themes & /api/theme & dashboard HTML selector (restoring original active_theme cleanly!)
    with TestClient(app) as client:
        res_t = client.get("/api/themes")
        assert res_t.status_code == 200
        t_data = res_t.json()
        orig_theme = t_data["active_theme"]
        assert len(t_data["themes"]) == 8
        assert client.post("/api/theme", json={"theme": "invalid_xyz"}).status_code == 400
        try:
            res_set = client.post("/api/theme", json={"theme": THEME_MARINE})
            assert res_set.status_code == 200
            assert res_set.json()["active_theme"] == THEME_MARINE
            assert "api_cost" not in json.dumps(res_set.json())
            html = client.get("/").text
            assert 'id="themeSelector"' in html
            assert "Biota Laut" in html and "Flora &amp; Jamur" in html and "Fenomena Alam" in html
        finally:
            client.post("/api/theme", json={"theme": orig_theme})


def test_token_leak_guards_thinking_sparse_json_downscale_and_failover_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 6 token-leak defenses: thinking clamps, failover <=4x cap, sparse clean tiles, JPEG downscale & batched retries."""
    import inspect
    import io

    import app.aivene_client as aiv_mod
    import app.script_tts_engine as script_mod
    import app.species_manager as sm_mod
    import app.vision_judge as vj_mod
    import app.vocalization_engine as voc_mod
    from app.quota_guard import AiveneFallbackRequired
    from app.script_tts_engine import SCRIPT_THINKING_BUDGET
    from app.vision_judge import _encode_vision_jpeg

    # 1. All 4 thinking-token leak sites explicitly disable/minimize thinking
    assert '"gemma-4"' in inspect.getsource(aiv_mod.call_aivene_json_sync)
    assert SCRIPT_THINKING_BUDGET == 0
    assert 'thinking_level="MINIMAL"' in inspect.getsource(script_mod.ScriptTTSEngine.generate_script)
    assert 'thinking_level="MINIMAL"' in inspect.getsource(sm_mod.SpeciesManager.expand_species_pool)
    assert 'thinking_level="MINIMAL"' in inspect.getsource(voc_mod.audit_vocalization_audio_with_ai)

    # 2. QuotaGuard transient failover capped at <= 4 Gemini calls (primary 2x + 2 backups 1x) instead of 12x!
    db = DatabaseManager(tmp_path / "tok_cap.db")
    db.initialize()
    monkeypatch.setenv("AIVENE_API_KEY", "fake-aivene-key")
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))

    async def _fast_sleep(_sec: float, _ev: Any = None) -> None:
        return None

    monkeypatch.setattr(qg, "_interruptible_sleep", _fast_sleep)
    tried_calls: list[str] = []

    def _always_bad_json(model_id: str) -> Any:
        tried_calls.append(model_id)
        raise ValueError("truncated JSON")

    with pytest.raises(AiveneFallbackRequired):
        asyncio.run(qg.execute_with_routing("vision", _always_bad_json))
    assert len(tried_calls) == 4  # 2 tries on primary + 1 each on 2 backups (capped, never 12!)
    assert len(set(tried_calls)) == 3

    # 3. _encode_vision_jpeg downscales 1080x1920 contact sheet to <=800x1424 while preserving 1080x1920 on disk
    big_sheet = tmp_path / "sheet.jpg"
    Image.new("RGB", (1080, 1920), (40, 110, 80)).save(big_sheet, format="JPEG", quality=92)
    encoded = _encode_vision_jpeg(big_sheet, max_size=(800, 1424), quality=82)
    with Image.open(io.BytesIO(encoded)) as scaled:
        assert scaled.size[0] <= 800 and scaled.size[1] <= 1424
    with Image.open(big_sheet) as orig:
        assert orig.size == (1080, 1920)

    # 4. Sparse clean-tile parser saves output tokens while remaining 100% fail-closed on defects & missing tiles
    verdicts = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {"tile": 1, "clean": True, "behavior": "hunting_foraging"},
                {"tile": 2, "clean": True, "has_human": True},
                {"tile": 3, "clean": True, "has_bird": False},
                {"tile": 4, "clean": False},
            ]
        },
        tile_count=5,
    )
    assert verdicts[0].clean is True and verdicts[0].has_bird is True and verdicts[0].has_bird_face is True
    assert verdicts[0].behavior == "hunting_foraging"
    assert verdicts[1].clean is False and verdicts[1].has_human is True
    assert verdicts[2].clean is False and verdicts[2].has_bird is False
    assert verdicts[3].clean is False and verdicts[3].has_bird is False and verdicts[3].has_bird_face is False
    assert verdicts[4].clean is False and verdicts[4].reason == "unverified_missing_tile"

    # Sparse rejected tile with ONLY face_cropped=true MUST preserve has_bird=True & has_bird_face=True
    # so Smart Zoom-Out Rescue (ambient_fit) is NOT blocked by fake no_wild_bird/no_bird_face tags!
    crop_verdicts = VisionJudge.parse_tile_audit_payload(
        {
            "tiles": [
                {"tile": 1, "clean": False, "face_cropped": True, "reason": "head cut at edge"},
                {"tile": 2, "clean": False, "face_cropped": True, "has_bird_face": False, "reason": "no head"},
            ]
        },
        tile_count=2,
    )
    assert crop_verdicts[0].clean is False and crop_verdicts[0].face_cropped is True
    assert crop_verdicts[0].has_bird is True and crop_verdicts[0].has_bird_face is True
    assert crop_verdicts[1].clean is False and crop_verdicts[1].has_bird_face is False

    # 6. Prolonged/repeated 503 cooldown on sole remaining Gemini model routes single call to Aivene immediately
    #    instead of stalling 90s+ (while keeping Gemini model in COOLDOWN, NOT permanently EXHAUSTED!)
    qg503 = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    for v_e in qg503.pools["vision"]:
        if v_e.model_id != "gemini-3.5-flash-lite":
            qg503.record_failure("vision", v_e.model_id, FakeAPIError(429, "Daily quota per day"))
    # Trigger escalated 2nd consecutive 503 (90s cooldown) on sole remaining model
    qg503.record_failure("vision", "gemini-3.5-flash-lite", FakeAPIError(503, "Overloaded #1"))
    qg503.model_states["gemini-3.5-flash-lite"].status = STATUS_ACTIVE
    qg503.record_failure("vision", "gemini-3.5-flash-lite", FakeAPIError(503, "Overloaded #2"))
    t0 = time.monotonic()
    with pytest.raises(AiveneFallbackRequired):
        asyncio.run(qg503.execute_with_routing("vision", lambda _m: "unused"))
    assert (time.monotonic() - t0) < 2.0  # Immediate bypass, zero 90s stall!
    assert qg503.model_states["gemini-3.5-flash-lite"].status == STATUS_COOLDOWN
    assert qg503.aivene_fallback_pools["vision"] is False

    # 5. Framing retries are batched in 4-frame grids (retry_b01) rather than 1 call per shot,
    #    and triage_thumbnails_for_ai_and_relevance executes cleanly without undefined frame_aspect NameError!
    assert "retry_b{r_batch_num:02d}" in inspect.getsource(vj_mod.VisionJudge.analyze_shots_framing)
    assert "frame_aspect" not in inspect.getsource(vj_mod.VisionJudge.triage_thumbnails_for_ai_and_relevance)
    assert "frame_aspect" not in inspect.getsource(vj_mod.VisionJudge.analyze_shots_framing)

    judge_t = VisionJudge(db=db, quota_guard=qg)
    thumb_p = tmp_path / "t1.jpg"
    Image.new("RGB", (160, 90), (60, 120, 60)).save(thumb_p, format="JPEG", quality=85)

    async def _fake_exec_vision(**_kw: Any) -> tuple[Any, Any, str]:
        return {"videos": [{"video": 1, "pass": True, "reason": "real wild bird"}]}, None, "gemini-3.1-flash-lite"

    monkeypatch.setattr(judge_t, "_execute_vision_json", _fake_exec_vision)
    t_verdicts = asyncio.run(
        judge_t.triage_thumbnails_for_ai_and_relevance(
            species={"common_name": "Bean Goose", "scientific_name": "Anser fabalis", "category": "waterfowl"},
            candidates=[("vid1", "Bean Goose 4K", [thumb_p])],
            work_dir=tmp_path / "triage_ok",
        )
    )
    assert t_verdicts["vid1"].passed is True


def test_720p_pixel_density_quality_gate_and_cfr_30fps_lanczos_output(tmp_path: Path) -> None:
    """Verify >=720p pixel-density/FPS/bitrate candidate acceptance and zero-drop Lanczos 30fps CFR output."""
    import subprocess
    from app.video_renderer import (
        CPU_FALLBACK_ENCODER,
        build_final_ffmpeg_cmd,
        build_shot_ffmpeg_cmd,
        probe_rendered_video_quality,
    )
    from app.vision_judge import ShotFramingPlan
    from app.youtube_scout import evaluate_stream_quality, pick_best_hd_stream_format

    # 1. Pixel-density >= 720p HD gate accepts standard 720p, vertical 720x1280, 4:3 960x720,
    #    cinematic ultrawide 1280x540 & 1920x804, while rejecting SD (<720p), low-FPS (<23fps), and blocky low-bitrate 720p!
    assert evaluate_stream_quality({"width": 1280, "height": 720, "vcodec": "avc1.64001f", "fps": 30, "tbr": 1800})[0] is True
    assert evaluate_stream_quality({"width": 720, "height": 1280, "vcodec": "avc1.64001f", "fps": 30, "tbr": 1900})[0] is True
    assert evaluate_stream_quality({"width": 1920, "height": 804, "vcodec": "avc1.640028", "fps": 24, "tbr": 2600})[0] is True
    assert evaluate_stream_quality({"width": 1280, "height": 540, "vcodec": "vp9", "fps": 25, "tbr": 900})[0] is True
    assert evaluate_stream_quality({"width": 960, "height": 720, "vcodec": "avc1.64001f", "fps": 30, "tbr": 1200})[0] is True

    # Reject SD (480p / 360p / 576p), choppy 15fps 720p, and severely over-compressed 300kbps H.264 720p
    assert evaluate_stream_quality({"width": 854, "height": 480, "vcodec": "avc1", "fps": 30, "tbr": 1200})[0] is False
    assert evaluate_stream_quality({"width": 1024, "height": 576, "vcodec": "avc1", "fps": 30, "tbr": 1200})[0] is False
    ok_fps, _, _, _, r_fps = evaluate_stream_quality({"width": 1280, "height": 720, "vcodec": "avc1", "fps": 15, "tbr": 1800})
    assert ok_fps is False and "low_fps" in r_fps
    ok_br, _, _, _, r_br = evaluate_stream_quality({"width": 1280, "height": 720, "vcodec": "avc1", "fps": 30, "tbr": 320})
    assert ok_br is False and "low_bitrate" in r_br

    # 2. Stream picker still prefers 1080p over 720p when both exist, and falls back smoothly to sharp 30fps 720p!
    mixed_fmts = [
        {"width": 1280, "height": 720, "vcodec": "avc1", "ext": "mp4", "protocol": "https", "fps": 24, "tbr": 1800, "url": "https://cdn/720_24.mp4"},
        {"width": 1280, "height": 720, "vcodec": "avc1", "ext": "mp4", "protocol": "https", "fps": 30, "tbr": 1750, "url": "https://cdn/720_30.mp4"},
        {"width": 1920, "height": 1080, "vcodec": "avc1", "ext": "mp4", "protocol": "https", "fps": 30, "tbr": 3500, "url": "https://cdn/1080_30.mp4"},
    ]
    assert pick_best_hd_stream_format(mixed_fmts, max_height=1080)[0] == "https://cdn/1080_30.mp4"  # type: ignore[index]
    # Without 1080p, selects crisp 30fps 720p over 24fps 720p
    assert pick_best_hd_stream_format(mixed_fmts[:2], max_height=1080)[0] == "https://cdn/720_30.mp4"  # type: ignore[index]

    # 3. Renderer enforces Lanczos upscaling, subtle unsharp, uniform 30000 timescale, and strict CFR fps=30
    shot_cmd = build_shot_ffmpeg_cmd(
        encoder=CPU_FALLBACK_ENCODER,
        clip_path=tmp_path / "in.mp4",
        trim_start=0.0,
        duration=2.0,
        loop_input=False,
        width=1080,
        height=1920,
        fps=30,
        output_path=tmp_path / "s.mp4",
        framing=ShotFramingPlan(mode="full_bleed"),
    )
    vf = shot_cmd[shot_cmd.index("-vf") + 1]
    assert "flags=lanczos" in vf and "unsharp=" in vf and "fps=30" in vf
    assert "-video_track_timescale" in shot_cmd

    final_cmd = build_final_ffmpeg_cmd(
        encoder=CPU_FALLBACK_ENCODER,
        concat_list_path=tmp_path / "c.txt",
        master_wav_path=tmp_path / "n.wav",
        ambience_path=tmp_path / "a.wav",
        music_path=None,
        local_ass_name="subtitles.ass",
        duration_sec=3.0,
        fps=30,
        mp4_path=tmp_path / "out.mp4",
    )
    fc = final_cmd[final_cmd.index("-filter_complex") + 1]
    assert "[0:v]fps=30,setpts=PTS-STARTPTS,ass=filename='subtitles.ass'" in fc
    assert "-video_track_timescale" in final_cmd

    # 4. Real FFmpeg end-to-end render from 720p 24fps source -> verified exact 30.00fps CFR output via ffprobe!
    src_720 = tmp_path / "src720_24fps.mp4"
    shot_out = tmp_path / "shot_cfr.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=1.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_720)],
        check=True,
        capture_output=True,
    )
    real_shot_cmd = build_shot_ffmpeg_cmd(
        encoder=CPU_FALLBACK_ENCODER,
        clip_path=src_720,
        trim_start=0.0,
        duration=1.2,
        loop_input=False,
        width=540,
        height=960,
        fps=30,
        output_path=shot_out,
        framing=ShotFramingPlan(mode="full_bleed"),
    )
    subprocess.run(real_shot_cmd, check=True, capture_output=True)
    info = probe_rendered_video_quality(shot_out)
    assert info["width"] == 540 and info["height"] == 960
    assert info["avg_fps"] >= 29.5


def test_gemini_pacific_time_quota_rollover(tmp_path: Path, monkeypatch):
    """Gemini Free Tier RPD resets at 00:00 America/Los_Angeles (15:00 WIB PST / 14:00 WIB PDT)."""
    from datetime import datetime, timezone
    import app.quota_guard as qg_mod
    from app.quota_guard import STATUS_ACTIVE, STATUS_EXHAUSTED, gemini_quota_day_str

    # Winter PST (UTC-8): 07:59 UTC (14:59 WIB) is still previous PT day; 08:01 UTC (15:01 WIB) rolls over!
    assert gemini_quota_day_str(datetime(2026, 12, 30, 7, 59, tzinfo=timezone.utc)) == "2026-12-29"
    assert gemini_quota_day_str(datetime(2026, 12, 30, 8, 1, tzinfo=timezone.utc)) == "2026-12-30"
    # Summer PDT (UTC-7): 06:59 UTC (13:59 WIB) vs 07:01 UTC (14:01 WIB)
    assert gemini_quota_day_str(datetime(2026, 7, 15, 6, 59, tzinfo=timezone.utc)) == "2026-07-14"
    assert gemini_quota_day_str(datetime(2026, 7, 15, 7, 1, tzinfo=timezone.utc)) == "2026-07-15"

    # Simulate QuotaGuard exhausting models before 00:00 PT, then crossing midnight PT -> auto-recovers to ACTIVE!
    fake_pt_day = {"d": "2026-12-29"}
    monkeypatch.setattr(qg_mod, "gemini_quota_day_str", lambda now=None: fake_pt_day["d"])

    db = DatabaseManager(tmp_path / "pt_quota.db")
    db.initialize()
    cfg_path = _copy_settings(tmp_path)
    guard = QuotaGuard(db, config_path=cfg_path)
    assert guard.get_snapshot()["quota_timezone"] == "America/Los_Angeles"
    assert guard.get_snapshot()["date"] == "2026-12-29"

    for mid, st in guard.model_states.items():
        st.status = STATUS_EXHAUSTED
        st.calls_today = 42
        st.consecutive_503s = 5
        st.exhausted_reason = "Daily quota (RPD) reached"
    guard.aivene_fallback_pools["vision"] = True

    # Still same PT day -> remains EXHAUSTED
    snap_before = guard.get_snapshot()
    assert all(m["status"] == STATUS_EXHAUSTED for m in snap_before["pools"]["vision"])

    # Cross 00:00 PT (15:00 WIB) -> all pools automatically reset to ACTIVE!
    fake_pt_day["d"] = "2026-12-30"
    snap_after = guard.get_snapshot()
    assert snap_after["date"] == "2026-12-30"
    assert all(m["status"] == STATUS_ACTIVE and m["calls_today"] == 0 for m in snap_after["pools"]["vision"])
    assert all(st.consecutive_503s == 0 for st in guard.model_states.values())
    assert snap_after["aivene_fallback"]["active_pools"]["vision"] is False


def test_wide_pan_stage1_contact_sheet_and_watermark_prompt(tmp_path: Path):
    """Stage 1 wide full-frame contact sheet exposes corner watermarks & Rule-of-Thirds subjects with external [MM:SS] header."""
    # Create a 16:9 frame with a red corner watermark on far top-right (outside 9:16 center strip!)
    # and a vivid green subject on the far left third.
    src_frame = tmp_path / "frame16x9.jpg"
    im = Image.new("RGB", (640, 360), color=(25, 35, 50))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 80, 140, 260], fill=(40, 230, 80))       # left-third bird
    draw.rectangle([540, 10, 630, 70], fill=(245, 30, 30))       # far top-right corner logo
    im.save(src_frame, format="JPEG", quality=95)

    frames_25 = [(float(i * 5), src_frame) for i in range(25)]

    # 1. Default wide_pan_view=False keeps exact 1080x1920 backward-compatible layout
    narrow_path, narrow_hashes = build_contact_sheet_9x16(frames_25, tmp_path / "narrow.jpg")
    with Image.open(narrow_path) as n_im:
        assert n_im.size == (1080, 1920)
    assert len(narrow_hashes) == 25

    # 2. wide_pan_view=True produces landscape 1440x920 (5x5) with external 22px dark header strip
    #    and preserves BOTH left-third bird (green) and far top-right corner watermark (red)!
    wide_path, wide_hashes = build_contact_sheet_9x16(frames_25, tmp_path / "wide.jpg", wide_pan_view=True)
    with Image.open(wide_path) as w_im:
        assert w_im.size == (1440, 920)
        assert w_im.width > w_im.height
        # Header strip at y=2..20 in tile (0,0) is dark header background (not red/green video pixels)
        hdr_px = w_im.getpixel((200, 10))
        assert hdr_px[0] < 35 and hdr_px[1] < 40 and hdr_px[2] < 55
        # Far top-right corner logo inside tile (0,0) is at x~260, y~22+16=38 -> visibly RED!
        logo_px = w_im.getpixel((265, 38))
        assert logo_px[0] > 180 and logo_px[1] < 80
        # Left-third green bird inside tile (0,0) is at x~36, y~22+80=102 -> visibly GREEN!
        bird_px = w_im.getpixel((36, 102))
        assert bird_px[1] > 170 and bird_px[0] < 90
    assert len(wide_hashes) == 25

    # 3. Vision prompt reflects external header strip & corner-watermark zero tolerance for both birds & non-bird themes
    db = DatabaseManager(tmp_path / "wide_prompt.db")
    cfg_path = _copy_settings(tmp_path)
    guard = QuotaGuard(db, config_path=cfg_path)
    vj = VisionJudge(db, guard)
    sp_bird = {"common_name": "Monk Parakeet", "scientific_name": "Myiopsitta monachus", "category": "parrot", "theme": "birds"}
    p_wide = vj._build_vision_prompt(sp_bird, "Wild Monk Parakeet", 120.0, [5.0, 20.0], wide_pan_view=True)
    assert "FULL-FRAME" in p_wide
    assert "separate dark header strip ABOVE the video image" in p_wide
    assert "ALL 4 CORNERS" in p_wide
    assert "left, center, or right side" in p_wide

    sp_marine = {"common_name": "Manta Ray", "scientific_name": "Mobula birostris", "category": "pelagic", "theme": "marine"}
    p_marine = vj._build_vision_prompt(sp_marine, "Wild Manta Ray", 120.0, [5.0, 20.0], wide_pan_view=True)
    assert "FULL-FRAME" in p_marine and "ALL 4 CORNERS" in p_marine

    # 4. Stage 0.5 Pre-Download Triage prompt explicitly catches persistent corner watermarks/logos/banners in Columns 2-4
    captured_prompt = {}

    async def _fake_exec_json(**kwargs):
        captured_prompt["prompt"] = kwargs["prompt"]
        return {"videos": [{"video": 1, "pass": False, "is_ai_or_cgi": False, "is_wrong_species_or_owl": False, "is_static_or_text_heavy": True, "reason": "persistent corner logo"}]}, None, "mock-vision"

    vj._execute_vision_json = _fake_exec_json  # type: ignore[method-assign]
    verdicts = asyncio.run(
        vj.triage_thumbnails_for_ai_and_relevance(
            species=sp_bird,
            candidates=[("wmVid01", "Monk Parakeet with logo", [src_frame, src_frame, src_frame, src_frame])],
            work_dir=tmp_path / "triage_work",
        )
    )
    assert "persistent corner watermarks, channel logos, website URLs/banners" in captured_prompt["prompt"]
    assert verdicts["wmVid01"].passed is False


def test_smart_end_of_round_footage_gate_prevents_wasteful_skips():
    """Smart quality gate saves rich multi-scene or abundant multi-video active footage while still blocking monotonous/short clips."""
    from app.worker import evaluate_end_of_round_footage_gate

    # 1. Case A: King Bird-of-Paradise (62s clean, 51s diverse across 6 scenes & 2 videos, 1 active behavior / 26s active) -> PASS!
    ok_a, note_a, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=62.0,
        effective_supply=58.9,
        diverse_supply=51.0,
        distinct_scenes=6,
        distinct_behaviors=1,
        active_behavior_sec=26.0,
        contributing_video_count=2,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_a is True and "rich multi-scene" in note_a

    # 2. Case B: Bateleur Eagle (140.8s clean, 46.2s diverse across 3 scenes & 2 videos, 1 active behavior / 96s active) -> PASS!
    ok_b, note_b, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=140.8,
        effective_supply=136.9,
        diverse_supply=46.2,
        distinct_scenes=3,
        distinct_behaviors=1,
        active_behavior_sec=96.0,
        contributing_video_count=2,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_b is True and "abundant multi-video" in note_b

    # 3. Monotonous 2-scene footage (Yellow-crowned Amazon: 51.3s, 2 scenes, 1 video) -> STILL REJECTED!
    ok_mono, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=51.3,
        effective_supply=49.9,
        diverse_supply=32.0,
        distinct_scenes=2,
        distinct_behaviors=1,
        active_behavior_sec=24.0,
        contributing_video_count=1,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_mono is False

    # 4. Passive motionless footage (0 active behaviors / 0s active) -> STILL REJECTED!
    ok_passive, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=95.0,
        effective_supply=88.0,
        diverse_supply=60.0,
        distinct_scenes=6,
        distinct_behaviors=0,
        active_behavior_sec=0.0,
        contributing_video_count=2,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_passive is False

    # 5. Short footage (<50s clean) -> STILL REJECTED!
    ok_short, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=45.0,
        effective_supply=43.0,
        diverse_supply=42.0,
        distinct_scenes=6,
        distinct_behaviors=3,
        active_behavior_sec=35.0,
        contributing_video_count=3,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_short is False


def test_progressive_wide_ambient_fit_and_reserve_zoom_rescue(tmp_path: Path):
    """Verify Tier-2 w=0.92 zoom-out rescue and >3 reserve tries + reserve zoom-out prevent Final Shot Gate aborts."""
    import subprocess
    import numpy as np
    import soundfile as sf
    from app import resolve_binary
    from app.script_tts_engine import DocumentaryScript, ScriptSegment
    from app.subtitle_engine import AlignedSegment, WordTiming, generate_ass_subtitles
    from app.video_renderer import DownloadedClipSegment, ShotFramingPlan, VideoRenderer
    from app.vision_judge import BirdFrameBox, compute_shot_framing_plan

    # 1. Medium-close head (>90% of 0.3164 full_bleed width with margins) proactively switches to ambient_fit
    b0 = BirdFrameBox(has_bird_face=True, head_x_min=0.20, head_x_max=0.42, head_y_min=0.20, head_y_max=0.48, body_x_min=0.18, body_x_max=0.48, body_y_min=0.20, body_y_max=0.78)
    b1 = BirdFrameBox(has_bird_face=True, head_x_min=0.54, head_x_max=0.76, head_y_min=0.20, head_y_max=0.48, body_x_min=0.50, body_x_max=0.80, body_y_min=0.20, body_y_max=0.78)
    plan_moving = compute_shot_framing_plan(b0, b1)
    assert plan_moving.mode == "ambient_fit"

    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available")

    # 2. End-to-end render_final_short:
    #    - Shot #1 fails initial shot_gate & Tier-1 (0.68) with 'face_cropped: head cut at edge', then PASSES Tier-2 (0.92)!
    #    - Shot #2 fails with 'text_or_graphic: corner logo', fails first 3 reserve tries, and SUCCEEDS on 4th reserve try via wide zoom-out!
    clips: list[DownloadedClipSegment] = []
    for idx in range(6):
        cp = tmp_path / f"src_{idx}.mp4"
        color = f"0x{20 + idx * 30:02x}{80 + idx * 20:02x}{140:02x}"
        subprocess.run(
            [ffmpeg_bin, "-y", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=15:duration=6", "-vf", f"drawbox=x=10:y=10:w=80:h=80:color={color}:t=fill", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(cp)],
            check=True,
            capture_output=True,
        )
        clips.append(
            DownloadedClipSegment(
                file_path=cp,
                video_id=f"vid_{idx}",
                action_tag="hook_behavior" if idx == 0 else "habitat_life",
                visual_quality_score=9.0 - idx * 0.1,
                local_start_sec=0.0,
                local_end_sec=5.5,
                source_start_sec=0.0,
                source_end_sec=5.5,
                scene_cluster_id=idx,
            )
        )

    wav_path = tmp_path / "narr.wav"
    sr = 24000
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.08 * np.sin(2 * np.pi * 220 * t), sr, subtype="PCM_16")
    ass_path = generate_ass_subtitles([WordTiming("Wild", 0.2, 1.0), WordTiming("bird", 1.2, 2.5)], tmp_path / "sub.ass", total_audio_duration=6.0)
    aligned = [
        AlignedSegment("hook_behavior", "Wild bird.", 0.0, 3.0),
        AlignedSegment("habitat_life", "In marsh.", 3.0, 6.0),
    ]
    script = DocumentaryScript(
        title="Test Rescue",
        description="Desc #Bird",
        hashtags=["#Bird"],
        segments=[ScriptSegment("hook_behavior", "Wild bird."), ScriptSegment("habitat_life", "In marsh.")],
        total_words=4,
        script_model_used="mock",
    )

    audit_labels_seen: list[str] = []

    class _FakeJudge:
        async def analyze_shots_framing(self, *, shots, **_kw):
            return {i: ShotFramingPlan(mode="full_bleed", has_bird_face=True) for i in range(len(shots))}

        async def audit_rendered_shots(self, *, shot_paths, audit_label="shot_gate", out_shot_phashes=None, **_kw):
            audit_labels_seen.append(audit_label)
            if out_shot_phashes is not None:
                import hashlib
                import imagehash
                for i in range(len(shot_paths)):
                    digest16 = hashlib.sha256(f"{audit_label}:{len(audit_labels_seen)}:{i}".encode()).hexdigest()[:16]
                    out_shot_phashes[i] = [imagehash.hex_to_hash(digest16)]
            if audit_label == "shot_gate":
                return {0: (False, "face_cropped: head cut at edge"), 1: (False, "text_or_graphic: corner logo")}
            if audit_label == "rescue_000_1":
                return {0: (False, "face_cropped: beak still touching edge")}
            if audit_label == "rescue_000_2":
                return {0: (True, "")}  # Tier-2 w=0.92 succeeds!
            if audit_label in ("repl_001_1", "repl_001_2", "repl_001_3"):
                return {0: (False, "text_or_graphic: watermark")}  # first 3 reserve tries fail!
            if audit_label == "repl_001_4":
                return {0: (False, "face_cropped: head cut at edge")}  # 4th reserve try fails ONLY for crop -> triggers replw_001_4!
            if audit_label == "replw_001_4":
                return {0: (True, "")}  # wide zoom-out on 4th reserve try succeeds!
            return {i: (True, "") for i in range(len(shot_paths))}

    db = DatabaseManager(tmp_path / "rescue.db")
    db.initialize()
    renderer = VideoRenderer(db=db, target_resolution=(360, 640), fps=15, encoder_preference=["libx264"])
    out = asyncio.run(
        renderer.render_final_short(
            species={"id": 1, "common_name": "Lesser Yellowlegs", "scientific_name": "Tringa flavipes", "category": "wader"},
            script=script,
            aligned_segments=aligned,
            downloaded_clips=clips,
            master_wav_path=wav_path,
            ass_path=ass_path,
            audio_duration_sec=6.0,
            job_dir=tmp_path / "job",
            clean_score_avg=95.0,
            candidates_used=4,
            source_video_ids=["vid_0", "vid_4"],
            vision_model_used="mock",
            tts_engine_used="kokoro",
            vision_judge=_FakeJudge(),
        )
    )
    try:
        assert out.mp4_path.exists()
        assert "rescue_000_2" in audit_labels_seen
        assert "repl_001_4" in audit_labels_seen and "replw_001_4" in audit_labels_seen
    finally:
        safe_cleanup(out.mp4_path.parent)


def test_stage2_resting_perching_preserves_stage1_behaviors_and_upgraded_gate():
    """Stage 1 behavior tags survive Stage 2 resting_perching snapshots, and upgraded gate rescues real multi-scene birds."""
    from app.vision_judge import normalize_behavior_highlights, sanitize_vision_payload
    from app.worker import evaluate_end_of_round_footage_gate

    # 1. Probing/gliding aliases + foraging_ecology high-score Stage-1 inference
    assert normalize_behavior_highlights("probing mudflat") == ("hunting_foraging",)
    assert normalize_behavior_highlights("gliding over marsh") == ("flight_soaring",)
    _, _, clips = sanitize_vision_payload(
        {
            "clean_percentage": 100,
            "usable_clips": [
                {"start_sec": 0.0, "end_sec": 20.0, "action_tag": "foraging_ecology", "visual_quality_score": 8.6, "behaviors": []}
            ],
        },
        video_id="ori01",
        video_url="https://youtube.com/watch?v=ori01",
        video_duration=60.0,
    )
    assert clips[0].behavior_highlights == ("hunting_foraging",)

    # 2. Piping Plover (54.1s clean, 4 scenes on 1 video, 3 behaviors / 40s active) -> PASSES!
    ok_plover, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=54.1,
        effective_supply=49.0,
        diverse_supply=41.6,
        distinct_scenes=4,
        distinct_behaviors=3,
        active_behavior_sec=40.0,
        contributing_video_count=1,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_plover is True

    # 3. Great Black-backed Gull (64.2s clean, 4 scenes across 3 videos, 1 behavior / 15s active) -> PASSES!
    ok_gull, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=64.2,
        effective_supply=61.5,
        diverse_supply=49.0,
        distinct_scenes=4,
        distinct_behaviors=1,
        active_behavior_sec=15.0,
        contributing_video_count=3,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_gull is True

    # 4. Yellow-faced Parrot (57.1s clean, 3 scenes across 2 videos, 1 behavior / 11s active) -> PASSES!
    ok_parrot, _, _, _ = evaluate_end_of_round_footage_gate(
        downloaded_total=57.1,
        effective_supply=52.0,
        diverse_supply=45.0,
        distinct_scenes=3,
        distinct_behaviors=1,
        active_behavior_sec=11.0,
        contributing_video_count=2,
        has_clustered_metadata=True,
        min_verified_clean_sec=50.0,
        min_packable_required=39.0,
        min_distinct_scenes=4,
        min_behaviors=2,
        min_active_behavior_sec=18.0,
    )
    assert ok_parrot is True


def test_short_script_auto_expansion_and_whisper_cpu_threads(tmp_path: Path, monkeypatch):
    """Under-written ~60w LLM draft automatically expands to target word count; Whisper sets explicit CPU threads."""
    import app.script_tts_engine as script_mod
    from app.aivene_client import AiveneResponse, _AiveneUsageMetadata
    from app.script_tts_engine import ScriptTTSEngine
    from app.subtitle_engine import SubtitleEngine

    # 1. Whisper CPU thread auto-configuration
    db = DatabaseManager(tmp_path / "exp.db")
    db.initialize()
    sub_eng = SubtitleEngine(db=db)
    captured_kw = {}

    class _DummyWhisper:
        def __init__(self, name, **kw):
            captured_kw["name"] = name
            captured_kw.update(kw)

    _, lbl = sub_eng._create_cpu_whisper_model(_DummyWhisper, "base.en")
    assert captured_kw["cpu_threads"] >= 2 and captured_kw["num_workers"] == 1
    assert "cpu/int8" in lbl

    # 2. Under-written 58-word draft (~9-10w/beat) triggers automatic expansion to ~90w
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("AIVENE_API_KEY", "test-key")
    qg = QuotaGuard(db=db, config_path=_copy_settings(tmp_path))
    eng = ScriptTTSEngine(db=db, quota_guard=qg)
    prompts_seen: list[str] = []

    def _fake_short_then_full(*, prompt: str, **_kw):
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            segs = [
                {"beat": i, "text": f"Bonaparte gull glides swiftly across cold northern coastal waters today {i}."}
                for i in range(1, 6)
            ] + [{"beat": 6, "text": "Tap like and subscribe right now for more wild birds."}]
        else:
            assert "LENGTH CORRECTION REQUIRED" in prompt
            segs = [
                {"beat": i, "text": f"Bonaparte gull glides swiftly across cold northern coastal waters while snatching tiny crustaceans from swirling tidal currents with remarkable agility {i}."}
                for i in range(1, 6)
            ] + [{"beat": 6, "text": "Tap like if this agile gull impressed you, and subscribe for more wild birds."}]
        out = {
            "title": "Bonaparte's Gull Coastal Flight",
            "thumbnail_hook": "Tiny Gull With Agile Flight",
            "video_hook": "Smallest Coastal Gull Hunter",
            "cta_overlay": "Like & Subscribe for Wild Birds",
            "description": "Wild gull facts. #BonapartesGull #Birds #Wildlife #Nature #Shorts",
            "segments": segs,
        }
        resp = AiveneResponse(text=json.dumps(out), model_id="qwen3.7-flash", usage_metadata=_AiveneUsageMetadata(800, 0, 200), raw_json={})
        return out, resp, "qwen3.7-flash"

    monkeypatch.setattr(script_mod, "call_aivene_json_sync", _fake_short_then_full)
    res = asyncio.run(
        eng.generate_script(
            {"common_name": "Bonaparte's Gull", "scientific_name": "Chroicocephalus philadelphia", "category": "seabird"},
            target_duration_sec=58.0,
        )
    )
    assert len(prompts_seen) == 2
    assert sum(len(s.text.split()) for s in res.segments) >= 85








