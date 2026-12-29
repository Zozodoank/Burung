"""SQLite database manager (WAL mode), schema migrations, crash recovery, and atomic queues."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from app import DB_PATH, OUTPUT_DIR, TEMP_DIR, local_today_str, safe_cleanup, utc_now_iso
from app.themes import CONCRETE_THEMES, THEME_ALL, THEME_BIRDS, THEME_PROFILES, normalize_selected_theme
from data.seed_species import (
    SEED_SPECIES,
    insert_species_rows,
    is_cryptic_or_ultra_rare,
    is_excluded_owl,
    is_terrestrial_ground_fowl,
    seed_species_if_empty,
)


class DatabaseManager:
    """Thread-safe SQLite WAL manager for AvianAutoStudio."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._log_hook: Optional[Callable[[dict[str, Any]], None]] = None

    def set_log_hook(self, hook: Optional[Callable[[dict[str, Any]], None]]) -> None:
        """Register an optional callback invoked whenever a log entry is stored."""
        self._log_hook = hook

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def initialize(self) -> None:
        """Create required tables, indexes, and run lightweight schema migrations."""
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS species (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        common_name TEXT NOT NULL UNIQUE,
                        scientific_name TEXT NOT NULL UNIQUE,
                        category TEXT NOT NULL,
                        theme TEXT NOT NULL DEFAULT 'birds',
                        status TEXT NOT NULL DEFAULT 'pending',
                        attempts INTEGER NOT NULL DEFAULT 0,
                        last_attempt_at TEXT,
                        output_dir TEXT,
                        error_note TEXT
                    );

                    CREATE TABLE IF NOT EXISTS processed_videos (
                        video_id TEXT PRIMARY KEY,
                        species_id INTEGER,
                        title TEXT,
                        clean_ratio REAL DEFAULT 0.0,
                        usable_seconds REAL DEFAULT 0.0,
                        verdict TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (species_id) REFERENCES species(id) ON DELETE SET NULL
                    );

                    CREATE TABLE IF NOT EXISTS render_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        species_id INTEGER,
                        mp4_path TEXT NOT NULL,
                        metadata_path TEXT NOT NULL,
                        cover_path TEXT NOT NULL,
                        duration_sec REAL NOT NULL,
                        clean_score_avg REAL NOT NULL,
                        candidates_used INTEGER NOT NULL,
                        vision_model_used TEXT,
                        script_model_used TEXT,
                        tts_engine_used TEXT,
                        encoder_used TEXT,
                        api_cost_usd REAL DEFAULT 0.0,
                        api_cost_idr REAL DEFAULT 0.0,
                        api_tokens_in INTEGER DEFAULT 0,
                        api_tokens_out INTEGER DEFAULT 0,
                        api_cost_breakdown_json TEXT,
                        theme TEXT NOT NULL DEFAULT 'birds',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (species_id) REFERENCES species(id) ON DELETE SET NULL
                    );

                    CREATE TABLE IF NOT EXISTS system_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        level TEXT NOT NULL,
                        module TEXT NOT NULL,
                        message TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_species_status_cat
                        ON species(status, category, id);
                    CREATE INDEX IF NOT EXISTS idx_processed_videos_species
                        ON processed_videos(species_id);
                    CREATE INDEX IF NOT EXISTS idx_render_history_created
                        ON render_history(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_system_logs_created
                        ON system_logs(id DESC);
                    """
                )
                self._run_migrations(conn)
            finally:
                conn.close()

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        """Ensure newer columns exist if upgrading an older studio.db file."""
        migrations: dict[str, list[tuple[str, str]]] = {
            "species": [
                ("theme", "TEXT NOT NULL DEFAULT 'birds'"),
                ("attempts", "INTEGER NOT NULL DEFAULT 0"),
                ("last_attempt_at", "TEXT"),
                ("output_dir", "TEXT"),
                ("error_note", "TEXT"),
            ],
            "render_history": [
                ("vision_model_used", "TEXT"),
                ("script_model_used", "TEXT"),
                ("tts_engine_used", "TEXT"),
                ("encoder_used", "TEXT"),
                ("api_cost_usd", "REAL DEFAULT 0.0"),
                ("api_cost_idr", "REAL DEFAULT 0.0"),
                ("api_tokens_in", "INTEGER DEFAULT 0"),
                ("api_tokens_out", "INTEGER DEFAULT 0"),
                ("api_cost_breakdown_json", "TEXT"),
                ("theme", "TEXT NOT NULL DEFAULT 'birds'"),
            ],
        }
        for table, cols in migrations.items():
            existing = {
                row["name"]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_species_theme_status_cat ON species(theme, status, category, id);"
        )

    def seed_initial_species(self) -> int:
        """Seed 160 initial authentic wild bird species if the species table is empty."""
        with self._lock:
            conn = self._connect()
            try:
                added = seed_species_if_empty(conn)
                return added
            finally:
                conn.close()

    def sync_true_bird_species_pool(self) -> dict[str, int]:
        """Exclude terrestrial ground fowl & owls (burung hantu), migrate marine penguins to seabird, and add missing wild birds."""
        excluded_count = 0
        excluded_owl_count = 0
        excluded_rare_count = 0
        migrated_count = 0
        added_count = 0
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    "SELECT id, common_name, scientific_name, category, status FROM species WHERE theme = 'birds'"
                ).fetchall()
                for row in rows:
                    sid = int(row["id"])
                    common = str(row["common_name"] or "")
                    sci = str(row["scientific_name"] or "")
                    cat = str(row["category"] or "")
                    st = str(row["status"] or "")
                    if is_terrestrial_ground_fowl(common, sci, cat):
                        if st in ("pending", "failed"):
                            conn.execute(
                                """
                                UPDATE species
                                SET status = 'skipped_excluded_fowl',
                                    error_note = 'Excluded: terrestrial ground fowl (unggas darat non-burung)'
                                WHERE id = ?
                                """,
                                (sid,),
                            )
                            excluded_count += 1
                    elif is_excluded_owl(common, sci, cat):
                        if st in ("pending", "failed", "skipped_low_footage"):
                            conn.execute(
                                """
                                UPDATE species
                                SET status = 'skipped_excluded_owl',
                                    error_note = 'Excluded: owl / burung hantu (minim adegan & rawan konten AI)'
                                WHERE id = ?
                                """,
                                (sid,),
                            )
                            excluded_owl_count += 1
                    elif is_cryptic_or_ultra_rare(common, sci):
                        if st in ("pending", "failed"):
                            conn.execute(
                                """
                                UPDATE species
                                SET status = 'skipped_too_rare',
                                    error_note = 'Excluded: ultra-rare / cryptic species (minim video 4K di YouTube)'
                                WHERE id = ?
                                """,
                                (sid,),
                            )
                            excluded_rare_count += 1
                    elif cat == "flightless":
                        conn.execute(
                            "UPDATE species SET category = 'seabird' WHERE id = ?",
                            (sid,),
                        )
                        migrated_count += 1

                if rows:
                    added_count = insert_species_rows(conn, SEED_SPECIES)
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {
            "excluded_fowl": excluded_count,
            "excluded_owls": excluded_owl_count,
            "excluded_rare": excluded_rare_count,
            "migrated_marine": migrated_count,
            "added_wild_birds": added_count,
        }

    def seed_all_theme_subjects(self) -> dict[str, int]:
        """Seed curated non-bird theme subjects (marine, mammals, insects, reptiles, flora_fungi, earth_wonders)."""
        added_by_theme: dict[str, int] = {}
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                for tid in CONCRETE_THEMES:
                    if tid == THEME_BIRDS:
                        continue
                    prof = THEME_PROFILES[tid]
                    inserted = 0
                    for common, sci, cat in prof.seed_subjects:
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO species (common_name, scientific_name, category, theme, status)
                            VALUES (?, ?, ?, ?, 'pending')
                            """,
                            (common.strip(), sci.strip(), cat.strip().lower(), tid),
                        )
                        if cur.rowcount and cur.rowcount > 0:
                            inserted += 1
                    added_by_theme[tid] = inserted
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return added_by_theme

    def add_species_batch(
        self,
        rows: Sequence[tuple[str, str, str]],
        *,
        theme: str = THEME_BIRDS,
    ) -> int:
        """Insert additional species/subjects via INSERT OR IGNORE and return inserted count."""
        norm_theme = normalize_selected_theme(theme)
        if norm_theme == THEME_ALL:
            norm_theme = THEME_BIRDS
        with self._lock:
            conn = self._connect()
            try:
                if norm_theme == THEME_BIRDS:
                    return insert_species_rows(conn, rows)
                inserted = 0
                conn.execute("BEGIN IMMEDIATE")
                for common, sci, cat in rows:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO species (common_name, scientific_name, category, theme, status)
                        VALUES (?, ?, ?, ?, 'pending')
                        """,
                        (str(common).strip(), str(sci).strip(), str(cat).strip().lower(), norm_theme),
                    )
                    if cur.rowcount and cur.rowcount > 0:
                        inserted += 1
                conn.execute("COMMIT")
                return inserted
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def recover_from_crash(self, temp_dir: Path = TEMP_DIR) -> dict[str, int]:
        """Reset interrupted 'processing' rows to 'pending' and purge orphan temp folders."""
        import os
        import socket

        # Safety guard: NEVER wipe live TEMP_DIR or active 'processing' species when test suite / TestClient
        # boots against the production workspace while a live uvicorn studio server is listening!
        try:
            is_prod_paths = (
                Path(temp_dir).resolve() == TEMP_DIR.resolve()
                and self.db_path.resolve() == DB_PATH.resolve()
            )
        except Exception:
            is_prod_paths = False

        if is_prod_paths:
            if os.getenv("AVIAN_TEST_RUNNER", "").strip() == "1" or "PYTEST_CURRENT_TEST" in os.environ:
                return {"recovered_species": 0, "cleaned_temp_items": 0}
            port = int(os.getenv("STUDIO_PORT", "8765") or 8765)
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                    # Another live studio process is already bound to STUDIO_PORT
                    return {"recovered_species": 0, "cleaned_temp_items": 0}
            except OSError:
                pass

        recovered_rows = 0
        cleaned_dirs = 0

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    """
                    UPDATE species
                    SET status = 'pending',
                        error_note = COALESCE(NULLIF(error_note, ''), 'Recovered after unclean shutdown')
                    WHERE status = 'processing'
                    """
                )
                recovered_rows = cursor.rowcount
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        if temp_dir.exists():
            for child in temp_dir.iterdir():
                if child.name == ".gitkeep":
                    continue
                if safe_cleanup(child):
                    cleaned_dirs += 1

        if recovered_rows > 0 or cleaned_dirs > 0:
            self.add_log(
                "WARNING",
                "SYSTEM",
                f"Startup crash recovery: reset {recovered_rows} interrupted species, "
                f"cleaned {cleaned_dirs} orphan temp item(s).",
            )
        return {"recovered_species": recovered_rows, "cleaned_temp_items": cleaned_dirs}

    def get_last_processed_category(self, theme: Optional[str] = None) -> Optional[str]:
        """Return category of the most recently attempted/completed species (optionally scoped by theme)."""
        with self._lock:
            conn = self._connect()
            try:
                if theme and theme != THEME_ALL:
                    row = conn.execute(
                        """
                        SELECT category
                        FROM species
                        WHERE last_attempt_at IS NOT NULL AND theme = ?
                        ORDER BY last_attempt_at DESC, id DESC
                        LIMIT 1
                        """,
                        (theme,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT category
                        FROM species
                        WHERE last_attempt_at IS NOT NULL
                        ORDER BY last_attempt_at DESC, id DESC
                        LIMIT 1
                        """
                    ).fetchone()
                return str(row["category"]) if row else None
            finally:
                conn.close()

    def get_last_processed_theme(self) -> Optional[str]:
        """Return theme of the most recently attempted/completed subject (for 'all' theme rotation)."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT theme
                    FROM species
                    WHERE last_attempt_at IS NOT NULL
                    ORDER BY last_attempt_at DESC, id DESC
                    LIMIT 1
                    """
                ).fetchone()
                return str(row["theme"]) if row else None
            finally:
                conn.close()

    def claim_next_species(
        self,
        category_order: Sequence[str],
        *,
        theme: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Atomically claim the next pending species respecting category (and optional theme) rotation."""
        norm_theme = normalize_selected_theme(theme) if theme is not None else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                chosen = None
                for cat in category_order:
                    if norm_theme and norm_theme != THEME_ALL:
                        candidates = conn.execute(
                            """
                            SELECT * FROM species
                            WHERE status = 'pending' AND theme = ? AND category = ?
                            ORDER BY attempts ASC, id ASC
                            LIMIT 20
                            """,
                            (norm_theme, cat),
                        ).fetchall()
                    else:
                        candidates = conn.execute(
                            """
                            SELECT * FROM species
                            WHERE status = 'pending' AND category = ?
                            ORDER BY attempts ASC, id ASC
                            LIMIT 20
                            """,
                            (cat,),
                        ).fetchall()
                    for row in candidates:
                        row_theme = str(row["theme"] or THEME_BIRDS)
                        if row_theme != THEME_BIRDS or not is_terrestrial_ground_fowl(
                            str(row["common_name"] or ""),
                            str(row["scientific_name"] or ""),
                            str(row["category"] or ""),
                        ):
                            chosen = row
                            break
                    if chosen is not None:
                        break

                if chosen is None:
                    if norm_theme and norm_theme != THEME_ALL:
                        candidates = conn.execute(
                            """
                            SELECT * FROM species
                            WHERE status = 'pending' AND theme = ?
                            ORDER BY attempts ASC, id ASC
                            LIMIT 50
                            """,
                            (norm_theme,),
                        ).fetchall()
                    else:
                        candidates = conn.execute(
                            """
                            SELECT * FROM species
                            WHERE status = 'pending'
                            ORDER BY attempts ASC, id ASC
                            LIMIT 50
                            """
                        ).fetchall()
                    for row in candidates:
                        row_theme = str(row["theme"] or THEME_BIRDS)
                        if row_theme != THEME_BIRDS or not is_terrestrial_ground_fowl(
                            str(row["common_name"] or ""),
                            str(row["scientific_name"] or ""),
                            str(row["category"] or ""),
                        ):
                            chosen = row
                            break

                if chosen is None:
                    conn.execute("COMMIT")
                    return None

                now_iso = utc_now_iso()
                conn.execute(
                    """
                    UPDATE species
                    SET status = 'processing',
                        attempts = attempts + 1,
                        last_attempt_at = ?,
                        error_note = NULL
                    WHERE id = ?
                    """,
                    (now_iso, chosen["id"]),
                )
                updated = conn.execute(
                    "SELECT * FROM species WHERE id = ?",
                    (chosen["id"],),
                ).fetchone()
                conn.execute("COMMIT")
                return dict(updated) if updated else None
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def mark_species_completed(self, species_id: int, output_dir: Path) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE species
                    SET status = 'completed',
                        output_dir = ?,
                        error_note = NULL
                    WHERE id = ?
                    """,
                    (str(output_dir), species_id),
                )
            finally:
                conn.close()

    def mark_species_skipped(self, species_id: int, reason: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE species
                    SET status = 'skipped_low_footage',
                        error_note = ?
                    WHERE id = ?
                    """,
                    (reason[:500], species_id),
                )
            finally:
                conn.close()

    def mark_species_failed(self, species_id: int, error_note: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE species
                    SET status = 'failed',
                        error_note = ?
                    WHERE id = ?
                    """,
                    (error_note[:500], species_id),
                )
            finally:
                conn.close()

    def reset_species_to_pending(self, species_id: int, note: str = "") -> None:
        """Restore a species back to pending (e.g., on quota auto-stop or force stop)."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE species
                    SET status = 'pending',
                        error_note = ?
                    WHERE id = ?
                    """,
                    (note[:500] if note else None, species_id),
                )
            finally:
                conn.close()

    def get_all_species_names(self, theme: Optional[str] = None) -> list[str]:
        with self._lock:
            conn = self._connect()
            try:
                if theme and theme != THEME_ALL:
                    rows = conn.execute(
                        "SELECT common_name FROM species WHERE theme = ? ORDER BY id ASC",
                        (theme,),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT common_name FROM species ORDER BY id ASC").fetchall()
                return [str(r["common_name"]) for r in rows]
            finally:
                conn.close()

    def get_species_count(self, theme: Optional[str] = None) -> int:
        with self._lock:
            conn = self._connect()
            try:
                if theme and theme != THEME_ALL:
                    return int(
                        conn.execute(
                            "SELECT COUNT(*) FROM species WHERE theme = ?", (theme,)
                        ).fetchone()[0]
                    )
                return int(conn.execute("SELECT COUNT(*) FROM species").fetchone()[0])
            finally:
                conn.close()

    def get_theme_counts(self) -> dict[str, dict[str, int]]:
        """Return {theme_id: {pending, completed, total}} for all concrete themes plus 'all'."""
        summary: dict[str, dict[str, int]] = {
            tid: {"pending": 0, "completed": 0, "total": 0} for tid in CONCRETE_THEMES
        }
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT theme, status, COUNT(*) AS cnt FROM species GROUP BY theme, status"
                ).fetchall()
                for r in rows:
                    tid = str(r["theme"] or THEME_BIRDS)
                    st = str(r["status"] or "")
                    cnt = int(r["cnt"] or 0)
                    bucket = summary.setdefault(tid, {"pending": 0, "completed": 0, "total": 0})
                    bucket["total"] += cnt
                    if st == "pending":
                        bucket["pending"] += cnt
                    elif st == "completed":
                        bucket["completed"] += cnt
            finally:
                conn.close()
        summary[THEME_ALL] = {
            "pending": sum(v["pending"] for v in summary.values()),
            "completed": sum(v["completed"] for v in summary.values()),
            "total": sum(v["total"] for v in summary.values()),
        }
        return summary

    def is_video_processed(self, video_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT 1 FROM processed_videos WHERE video_id = ? LIMIT 1",
                    (video_id,),
                ).fetchone()
                return row is not None
            finally:
                conn.close()

    def record_processed_video(
        self,
        video_id: str,
        species_id: Optional[int],
        title: str,
        clean_ratio: float,
        usable_seconds: float,
        verdict: str,
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO processed_videos
                        (video_id, species_id, title, clean_ratio, usable_seconds, verdict, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        video_id,
                        species_id,
                        title[:300],
                        round(float(clean_ratio), 2),
                        round(float(usable_seconds), 2),
                        verdict,
                        utc_now_iso(),
                    ),
                )
            finally:
                conn.close()

    def record_render_history(
        self,
        *,
        species_id: int,
        mp4_path: Path,
        metadata_path: Path,
        cover_path: Path,
        duration_sec: float,
        clean_score_avg: float,
        candidates_used: int,
        vision_model_used: str,
        script_model_used: str,
        tts_engine_used: str,
        encoder_used: str,
        api_cost_summary: Optional[dict[str, Any]] = None,
        theme: str = THEME_BIRDS,
    ) -> int:
        cost_usd = float((api_cost_summary or {}).get("total_cost_usd", 0.0) or 0.0)
        cost_idr = float((api_cost_summary or {}).get("total_cost_idr", 0.0) or 0.0)
        tokens_in = int((api_cost_summary or {}).get("total_input_tokens", 0) or 0)
        tokens_out = int((api_cost_summary or {}).get("total_output_tokens", 0) or 0)
        breakdown_json = (
            json.dumps(api_cost_summary, ensure_ascii=False)
            if isinstance(api_cost_summary, dict)
            else None
        )
        norm_theme = normalize_selected_theme(theme)
        if norm_theme == THEME_ALL:
            norm_theme = THEME_BIRDS
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO render_history (
                        species_id, mp4_path, metadata_path, cover_path,
                        duration_sec, clean_score_avg, candidates_used,
                        vision_model_used, script_model_used, tts_engine_used,
                        encoder_used, api_cost_usd, api_cost_idr,
                        api_tokens_in, api_tokens_out, api_cost_breakdown_json,
                        theme, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        species_id,
                        str(mp4_path),
                        str(metadata_path),
                        str(cover_path),
                        round(float(duration_sec), 2),
                        round(float(clean_score_avg), 2),
                        int(candidates_used),
                        vision_model_used,
                        script_model_used,
                        tts_engine_used,
                        encoder_used,
                        round(cost_usd, 6),
                        round(cost_idr, 2),
                        tokens_in,
                        tokens_out,
                        breakdown_json,
                        norm_theme,
                        utc_now_iso(),
                    ),
                )
                return int(cursor.lastrowid or 0)
            finally:
                conn.close()

    def get_render_by_id(self, render_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT rh.*, s.common_name, s.scientific_name, s.category
                    FROM render_history rh
                    LEFT JOIN species s ON s.id = rh.species_id
                    WHERE rh.id = ?
                    """,
                    (render_id,),
                ).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def delete_render_record(self, render_id: int) -> Optional[dict[str, Any]]:
        """Delete a single render_history row and clear matching species.output_dir pointer."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT rh.*, s.common_name, s.scientific_name, s.category
                    FROM render_history rh
                    LEFT JOIN species s ON s.id = rh.species_id
                    WHERE rh.id = ?
                    """,
                    (render_id,),
                ).fetchone()
                if row is None:
                    return None
                record = dict(row)
                conn.execute("DELETE FROM render_history WHERE id = ?", (render_id,))
                mp4_parent = str(Path(str(record.get("mp4_path") or "")).parent)
                if record.get("species_id") and mp4_parent:
                    conn.execute(
                        "UPDATE species SET output_dir = NULL WHERE id = ? AND output_dir = ?",
                        (record["species_id"], mp4_parent),
                    )
                return record
            finally:
                conn.close()

    def list_all_render_records(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT rh.*, s.common_name, s.scientific_name, s.category
                    FROM render_history rh
                    LEFT JOIN species s ON s.id = rh.species_id
                    ORDER BY rh.id DESC
                    """
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def has_other_render_in_folder(self, folder: Path, *, exclude_render_id: int) -> bool:
        target_str = str(folder.resolve())
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, mp4_path FROM render_history WHERE id != ?",
                    (exclude_render_id,),
                ).fetchall()
                for r in rows:
                    try:
                        if str(Path(str(r["mp4_path"])).resolve().parent) == target_str:
                            return True
                    except Exception:
                        continue
                return False
            finally:
                conn.close()

    def get_recent_outputs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT rh.*, s.common_name, s.scientific_name, s.category,
                           COALESCE(NULLIF(rh.theme, ''), s.theme, 'birds') AS theme
                    FROM render_history rh
                    LEFT JOIN species s ON s.id = rh.species_id
                    ORDER BY rh.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                enriched: list[dict[str, Any]] = []
                out_root = OUTPUT_DIR.resolve()
                for r in rows:
                    row = dict(r)
                    cover_web_url = None
                    thumb_titled_web_url = None
                    has_titled_thumb = False
                    title = ""
                    description = ""
                    hashtags: list[str] = []
                    thumbnail_hook = ""
                    video_hook = ""
                    hook_style = ""
                    cta_overlay = ""
                    api_cost_breakdown: dict[str, Any] = {}

                    try:
                        raw_cost_json = row.get("api_cost_breakdown_json")
                        if raw_cost_json:
                            parsed_cost = json.loads(str(raw_cost_json))
                            if isinstance(parsed_cost, dict):
                                api_cost_breakdown = parsed_cost
                    except Exception:
                        pass

                    try:
                        cover_p = Path(str(row.get("cover_path", "")))
                        if cover_p.exists():
                            rel = cover_p.resolve().relative_to(out_root)
                            cover_web_url = f"/output/{rel.as_posix()}"
                        titled_p = cover_p.parent / "thumbnail_titled.jpg"
                        if titled_p.exists():
                            rel_t = titled_p.resolve().relative_to(out_root)
                            thumb_titled_web_url = f"/output/{rel_t.as_posix()}"
                            has_titled_thumb = True
                    except Exception:
                        pass

                    try:
                        meta_p = Path(str(row.get("metadata_path", "")))
                        if meta_p.exists():
                            meta = json.loads(meta_p.read_text(encoding="utf-8"))
                            title = str(meta.get("title") or "").strip()
                            description = str(meta.get("description") or "").strip()
                            raw_tags = meta.get("hashtags")
                            if isinstance(raw_tags, list):
                                hashtags = [str(t).strip() for t in raw_tags if str(t).strip()]
                            hook_meta = meta.get("hook")
                            if isinstance(hook_meta, dict):
                                thumbnail_hook = str(hook_meta.get("thumbnail_hook") or "").strip()
                                video_hook = str(hook_meta.get("video_hook") or "").strip()
                                hook_style = str(hook_meta.get("style") or "").strip()
                            cta_meta = meta.get("cta")
                            if isinstance(cta_meta, dict):
                                cta_overlay = str(cta_meta.get("overlay") or "").strip()
                            if not api_cost_breakdown and isinstance(meta.get("api_cost"), dict):
                                api_cost_breakdown = meta["api_cost"]
                    except Exception:
                        pass

                    row["cover_web_url"] = cover_web_url
                    row["thumbnail_titled_web_url"] = thumb_titled_web_url
                    row["has_titled_thumbnail"] = has_titled_thumb
                    row["title"] = title or str(row.get("common_name") or "Wild Bird Short")
                    row["description"] = description
                    row["hashtags"] = hashtags
                    row["thumbnail_hook"] = thumbnail_hook
                    row["video_hook"] = video_hook
                    row["hook_style"] = hook_style
                    row["cta_overlay"] = cta_overlay
                    row["api_cost_usd"] = round(float(row.get("api_cost_usd") or 0.0), 6)
                    row["api_cost_idr"] = round(float(row.get("api_cost_idr") or 0.0), 2)
                    row["api_tokens_in"] = int(row.get("api_tokens_in") or 0)
                    row["api_tokens_out"] = int(row.get("api_tokens_out") or 0)
                    row["api_cost_breakdown"] = api_cost_breakdown
                    enriched.append(row)
                return enriched
            finally:
                conn.close()

    def get_kpis(self, theme: Optional[str] = None) -> dict[str, Any]:
        """Compute dashboard KPI metrics and per-job API cost aggregates aligned to local calendar day."""
        today_prefix_local = local_today_str()
        norm_theme = normalize_selected_theme(theme) if theme is not None else None
        theme_counts = self.get_theme_counts()
        with self._lock:
            conn = self._connect()
            try:
                if norm_theme and norm_theme != THEME_ALL:
                    counts_rows = conn.execute(
                        "SELECT status, COUNT(*) AS cnt FROM species WHERE theme = ? GROUP BY status",
                        (norm_theme,),
                    ).fetchall()
                else:
                    counts_rows = conn.execute(
                        "SELECT status, COUNT(*) AS cnt FROM species GROUP BY status"
                    ).fetchall()
                status_map = {str(r["status"]): int(r["cnt"]) for r in counts_rows}

                today_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt,
                           COALESCE(SUM(api_cost_usd), 0.0) AS cost_usd,
                           COALESCE(SUM(api_cost_idr), 0.0) AS cost_idr
                    FROM render_history
                    WHERE date(created_at, 'localtime') = ?
                    """,
                    (today_prefix_local,),
                ).fetchone()
                completed_today = int(today_row["cnt"] or 0)
                cost_today_usd = float(today_row["cost_usd"] or 0.0)
                cost_today_idr = float(today_row["cost_idr"] or 0.0)

                total_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt,
                           COALESCE(SUM(api_cost_usd), 0.0) AS cost_usd,
                           COALESCE(SUM(api_cost_idr), 0.0) AS cost_idr,
                           COALESCE(AVG(CASE WHEN api_cost_usd > 0 THEN api_cost_usd END), 0.0) AS avg_usd,
                           COALESCE(AVG(CASE WHEN api_cost_idr > 0 THEN api_cost_idr END), 0.0) AS avg_idr
                    FROM render_history
                    """
                ).fetchone()
                total_renders = int(total_row["cnt"] or 0)
                cost_total_usd = float(total_row["cost_usd"] or 0.0)
                cost_total_idr = float(total_row["cost_idr"] or 0.0)
                avg_cost_usd = float(total_row["avg_usd"] or 0.0)
                avg_cost_idr = float(total_row["avg_idr"] or 0.0)
                total_species = sum(status_map.values())

                return {
                    "completed_today": completed_today,
                    "total_completed": max(total_renders, status_map.get("completed", 0)),
                    "skipped_low_footage": status_map.get("skipped_low_footage", 0),
                    "pending_species": status_map.get("pending", 0),
                    "processing_species": status_map.get("processing", 0),
                    "failed_species": status_map.get("failed", 0),
                    "total_species": total_species,
                    "active_theme": norm_theme or THEME_ALL,
                    "theme_counts": theme_counts,
                    "api_cost_today_usd": round(cost_today_usd, 6),
                    "api_cost_today_idr": round(cost_today_idr, 2),
                    "api_cost_total_usd": round(cost_total_usd, 6),
                    "api_cost_total_idr": round(cost_total_idr, 2),
                    "avg_cost_per_job_usd": round(avg_cost_usd, 6),
                    "avg_cost_per_job_idr": round(avg_cost_idr, 2),
                }
            finally:
                conn.close()

    def add_log(self, level: str, module: str, message: str) -> dict[str, Any]:
        """Insert a structured log into SQLite and trigger real-time broadcast hook."""
        entry = {
            "level": level.upper(),
            "module": module.upper(),
            "message": str(message),
            "created_at": utc_now_iso(),
        }
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO system_logs (level, module, message, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (entry["level"], entry["module"], entry["message"], entry["created_at"]),
                )
                entry["id"] = int(cur.lastrowid or 0)
                # Keep table compact on long-running overnight batches
                if entry["id"] % 500 == 0:
                    conn.execute(
                        """
                        DELETE FROM system_logs
                        WHERE id NOT IN (
                            SELECT id FROM system_logs ORDER BY id DESC LIMIT 4000
                        )
                        """
                    )
            finally:
                conn.close()

        if self._log_hook is not None:
            try:
                self._log_hook(entry)
            except Exception:
                pass
        return entry

    def get_recent_logs(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, level, module, message, created_at
                    FROM system_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in reversed(rows)]
            finally:
                conn.close()
