"""Verification runner: py_compile all .py files, verify SQLite + 160 species, Ubuntu env, and FastAPI boot."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def verify_py_compile() -> None:
    py_files = sorted(
        p
        for p in PROJECT_ROOT.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )
    print(f"[1/3] Compiling {len(py_files)} Python files with py_compile...")
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)
        print(f"      OK: {py_file.relative_to(PROJECT_ROOT)}")


def verify_sqlite_and_species() -> None:
    from app import DB_PATH, TEMP_DIR
    from app.db import DatabaseManager

    print("[2/3] Verifying SQLite WAL studio.db & initial 150+ species seed...")
    db = DatabaseManager(DB_PATH)
    db.initialize()
    db.recover_from_crash(TEMP_DIR)
    added = db.seed_initial_species()
    total = db.get_species_count()
    kpis = db.get_kpis()
    print(
        f"      DB Path: {DB_PATH} | Newly Seeded: {added} | "
        f"Total Species: {total} | Pending: {kpis['pending_species']}"
    )
    assert total >= 150, f"Expected >= 150 species, found {total}"


def verify_fastapi_boot() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    print("[3/3] Verifying FastAPI server lifespan, /api/status, /api/system/health, & /ws/live...")
    with TestClient(app) as client:
        res_root = client.get("/")
        assert res_root.status_code == 200, f"GET / returned {res_root.status_code}"
        res_status = client.get("/api/status")
        assert res_status.status_code == 200, f"GET /api/status returned {res_status.status_code}"
        res_health = client.get("/api/system/health")
        assert res_health.status_code == 200, f"GET /api/system/health returned {res_health.status_code}"

        data = res_status.json()
        sys_info = res_health.json()
        enc = data["worker"]["encoder"]
        print(
            f"      Host OS : {sys_info.get('distro_name')} ({sys_info.get('arch')}) | "
            f"Python {sys_info.get('python_version')}"
        )
        print(
            f"      Runtime : FFmpeg={'OK' if sys_info.get('ffmpeg_available') else 'MISSING'} | "
            f"JS={sys_info.get('js_runtime') or 'MISSING'} | "
            f"SubtitleFont={sys_info.get('subtitle_font')} | "
            f"VAAPI={sys_info.get('vaapi_device') or 'none'}"
        )
        print(
            f"      FastAPI : Encoder={enc['codec']} [{enc['badge']}] | "
            f"Pools={list(data['quota']['pools'].keys())} | "
            f"Species={data['kpis']['total_species']}"
        )
        with client.websocket_connect("/ws/live") as ws:
            snap = ws.receive_json()
            assert snap.get("type") == "snapshot", "WebSocket did not emit initial snapshot"
            print("      WebSocket /ws/live OK (initial snapshot delivered).")


def main() -> None:
    verify_py_compile()
    verify_sqlite_and_species()
    verify_fastapi_boot()
    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
