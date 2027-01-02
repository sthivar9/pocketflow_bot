from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from juli.config import DEFAULT_CITY, DEFAULT_TIMEZONE

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "conversations.db"
CURRENT_SCHEMA_VERSION = 4


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ConversationMemory:
    """Thread-safe, WAL-enabled SQLite store with migrations, online backups, and privacy controls."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.getenv("DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._init_db()

    def _raw_connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._raw_connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write_conn(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._raw_connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._write_conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            self._run_migrations(conn)

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        version = int(conn.execute("PRAGMA user_version;").fetchone()[0])

        if version < 1:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat_id_id
                    ON messages (chat_id, id);

                CREATE TABLE IF NOT EXISTS subscribers (
                    chat_id INTEGER PRIMARY KEY,
                    city TEXT NOT NULL DEFAULT 'New Delhi',
                    timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS analysis_state (
                    chat_id INTEGER PRIMARY KEY,
                    last_analyzed_msg_id INTEGER NOT NULL DEFAULT 0,
                    last_analyzed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_notes_chat_id ON notes (chat_id, id);

                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_todos_chat_id ON todos (chat_id, done, id);

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(chat_id, key)
                );
                CREATE INDEX IF NOT EXISTS idx_facts_chat_id ON facts (chat_id);

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('plain', 'task')) DEFAULT 'plain',
                    message TEXT NOT NULL,
                    schedule_type TEXT NOT NULL CHECK(schedule_type IN ('once', 'daily', 'weekdays', 'weekly', 'cron')),
                    schedule_value TEXT NOT NULL,
                    timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                    next_run_at TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    last_run_at TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders (active, next_run_at);

                CREATE TABLE IF NOT EXISTS interests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    category TEXT NOT NULL CHECK(category IN ('topic', 'interest', 'place', 'event')) DEFAULT 'interest',
                    name TEXT NOT NULL,
                    query TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(chat_id, category, name)
                );
                CREATE INDEX IF NOT EXISTS idx_interests_chat_active ON interests (chat_id, active);

                CREATE TABLE IF NOT EXISTS personality_traits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    trait TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(chat_id, trait)
                );
                CREATE INDEX IF NOT EXISTS idx_personality_chat ON personality_traits (chat_id);

                CREATE TABLE IF NOT EXISTS seen_alerts (
                    chat_id INTEGER NOT NULL,
                    item_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    seen_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (chat_id, item_hash)
                );

                CREATE TABLE IF NOT EXISTS pending_actions (
                    token TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'confirmed', 'cancelled', 'expired')) DEFAULT 'pending',
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_pending_chat_status ON pending_actions (chat_id, status);
                """
            )
            conn.execute("PRAGMA user_version = 1;")
            version = 1

        if version < 2:
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(subscribers);").fetchall()}
            if "monitoring_enabled" not in cols:
                conn.execute("ALTER TABLE subscribers ADD COLUMN monitoring_enabled INTEGER NOT NULL DEFAULT 1;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS queued_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    category TEXT NOT NULL DEFAULT 'interest',
                    interest TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    snippet TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_queued_alerts_chat ON queued_alerts (chat_id, id);"
            )
            conn.execute("PRAGMA user_version = 2;")
            version = 2

        if version < 3:
            msg_cols = {row["name"] for row in conn.execute("PRAGMA table_info(messages);").fetchall()}
            if "update_id" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN update_id INTEGER;")
            if "telegram_message_id" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN telegram_message_id INTEGER;")
            if "message_kind" not in msg_cols:
                conn.execute("ALTER TABLE messages ADD COLUMN message_kind TEXT NOT NULL DEFAULT 'chat';")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_dedup_update
                    ON messages (chat_id, role, update_id)
                    WHERE update_id IS NOT NULL;
                """
            )
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS message_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    message_text TEXT NOT NULL,
                    message_kind TEXT NOT NULL DEFAULT 'chat',
                    status TEXT NOT NULL CHECK(status IN ('pending', 'sent', 'failed')) DEFAULT 'pending',
                    telegram_message_id INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    sent_at TEXT,
                    last_error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_outbox_status ON message_outbox (status, id);
                CREATE INDEX IF NOT EXISTS idx_outbox_chat ON message_outbox (chat_id, id);

                CREATE TABLE IF NOT EXISTS scheduler_jobs (
                    job_key TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    chat_id INTEGER,
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'claimed', 'completed', 'failed')) DEFAULT 'pending',
                    owner_id TEXT,
                    lease_until TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    completed_at TEXT,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_scheduler_jobs_status_due
                    ON scheduler_jobs (status, due_at);

                CREATE TABLE IF NOT EXISTS persona_state (
                    chat_id INTEGER PRIMARY KEY,
                    user_name TEXT,
                    preferred_tone TEXT,
                    playful_opt_in INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER,
                    stage_override INTEGER,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS persona_days (
                    chat_id INTEGER NOT NULL,
                    day TEXT NOT NULL,
                    signal_type TEXT NOT NULL DEFAULT 'chat',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (chat_id, day)
                );

                CREATE TABLE IF NOT EXISTS initiative_settings (
                    chat_id INTEGER PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    frequency TEXT NOT NULL CHECK(frequency IN ('low', 'normal')) DEFAULT 'normal',
                    unanswered_count INTEGER NOT NULL DEFAULT 0,
                    last_sent_at TEXT,
                    last_reply_at TEXT,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS initiative_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    candidate_key TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('reserved', 'sent', 'skipped', 'failed')) DEFAULT 'reserved',
                    skip_reason TEXT,
                    sent_at TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_initiative_log_chat_status
                    ON initiative_log (chat_id, status, sent_at);
                """
            )
            conn.execute("PRAGMA user_version = 3;")
            version = 3

        if version < 4:
            interest_cols = {row["name"] for row in conn.execute("PRAGMA table_info(interests);").fetchall()}
            if "last_alerted_at" not in interest_cols:
                conn.execute("ALTER TABLE interests ADD COLUMN last_alerted_at TEXT;")
            if "mention_count" not in interest_cols:
                conn.execute("ALTER TABLE interests ADD COLUMN mention_count INTEGER NOT NULL DEFAULT 1;")
            if "last_mentioned_at" not in interest_cols:
                conn.execute("ALTER TABLE interests ADD COLUMN last_mentioned_at TEXT;")
                conn.execute("UPDATE interests SET last_mentioned_at = updated_at WHERE last_mentioned_at IS NULL;")

            queued_cols = {row["name"] for row in conn.execute("PRAGMA table_info(queued_alerts);").fetchall()}
            if "interest_id" not in queued_cols:
                conn.execute("ALTER TABLE queued_alerts ADD COLUMN interest_id INTEGER;")
            if "item_hash" not in queued_cols:
                conn.execute("ALTER TABLE queued_alerts ADD COLUMN item_hash TEXT NOT NULL DEFAULT '';")
            if "summary" not in queued_cols:
                conn.execute("ALTER TABLE queued_alerts ADD COLUMN summary TEXT NOT NULL DEFAULT '';")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS alert_delivery_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    item_hash TEXT NOT NULL,
                    interest_id INTEGER,
                    delivered_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alert_delivery_chat_date
                    ON alert_delivery_log (chat_id, delivered_at);
                """
            )
            conn.execute("PRAGMA user_version = 4;")

    def get_schema_version(self) -> int:
        with self._read_conn() as conn:
            return int(conn.execute("PRAGMA user_version;").fetchone()[0])

    def get_journal_mode(self) -> str:
        with self._read_conn() as conn:
            return str(conn.execute("PRAGMA journal_mode;").fetchone()[0])

    def get_db_size_bytes(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.exists():
                total += candidate.stat().st_size
        return total

    def checkpoint(self) -> None:
        """Flush WAL frames back into the main SQLite file on graceful shutdown."""
        with self._write_conn() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def backup_database(self, backup_dir: str | Path | None = None, *, keep: int = 7) -> Path:
        """Create a consistent online snapshot using sqlite3.Connection.backup and prune old ones."""
        dest_dir = Path(backup_dir) if backup_dir else (self.db_path.parent / "backups")
        dest_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest_path = dest_dir / f"{self.db_path.stem}_{stamp}.db"

        with self._write_lock:
            src = self._raw_connect()
            dst = sqlite3.connect(dest_path)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()

        # Keep only the most recent `keep` snapshots.
        if keep > 0:
            pattern = f"{self.db_path.stem}_*.db"
            snapshots = sorted(dest_dir.glob(pattern), key=lambda p: p.name, reverse=True)
            for old in snapshots[keep:]:
                try:
                    old.unlink()
                except OSError:
                    pass

        return dest_path

    # ---- Messages (chat history) ----

    def add_message(
        self,
        chat_id: int,
        role: str,
        content: str,
        *,
        update_id: int | None = None,
        telegram_message_id: int | None = None,
        message_kind: str = "chat",
    ) -> int:
        with self._write_conn() as conn:
            if update_id is not None:
                existing = conn.execute(
                    "SELECT id FROM messages WHERE chat_id = ? AND role = ? AND update_id = ?",
                    (chat_id, role, update_id),
                ).fetchone()
                if existing:
                    return int(existing["id"])
            cursor = conn.execute(
                """
                INSERT INTO messages (chat_id, role, content, update_id, telegram_message_id, message_kind)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, role, content, update_id, telegram_message_id, message_kind),
            )
            return int(cursor.lastrowid)

    def has_inbound_update(self, chat_id: int, update_id: int) -> bool:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM messages WHERE chat_id = ? AND role = 'user' AND update_id = ?",
                (chat_id, update_id),
            ).fetchone()
        return row is not None

    def get_history(self, chat_id: int, limit: int = 20) -> list[dict[str, str]]:
        """Return the most recent plain chat turns; proactive sends (greetings, alerts, reminders) are excluded."""
        if limit <= 0:
            return []
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE chat_id = ? AND message_kind = 'chat'
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def search_messages(
        self,
        chat_id: int,
        query: str = "",
        *,
        date_prefix: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, str]]:
        """Search older chat messages for a chat by keyword and/or YYYY-MM-DD date prefix."""
        clean_query = (query or "").strip()
        clean_date = (date_prefix or "").strip()
        if not clean_query and not clean_date:
            return []

        capped_limit = max(1, min(int(limit), 25))
        clauses = ["chat_id = ?"]
        params: list[object] = [chat_id]

        if clean_query:
            escaped = clean_query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("content LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")
        if clean_date:
            clauses.append("created_at LIKE ?")
            params.append(f"{clean_date}%")

        where_sql = " AND ".join(clauses)
        params.append(capped_limit)
        with self._read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT role, content, created_at, message_kind
                FROM messages
                WHERE {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [
            {
                "role": str(row["role"]),
                "content": str(row["content"]),
                "created_at": str(row["created_at"] or ""),
                "message_kind": str(row["message_kind"] or "chat"),
            }
            for row in reversed(rows)
        ]

    def clear_history(self, chat_id: int) -> int:
        with self._write_conn() as conn:
            cursor = conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            conn.execute(
                "INSERT INTO analysis_state (chat_id, last_analyzed_msg_id, last_analyzed_at) "
                "VALUES (?, 0, NULL) "
                "ON CONFLICT(chat_id) DO UPDATE SET last_analyzed_msg_id = 0",
                (chat_id,),
            )
            return cursor.rowcount

    def get_unanalyzed_messages(self, chat_id: int, limit: int = 30) -> list[dict]:
        with self._read_conn() as conn:
            state = conn.execute(
                "SELECT last_analyzed_msg_id FROM analysis_state WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            last_id = int(state["last_analyzed_msg_id"]) if state else 0
            # Only user-authored rows are analyzed, so Juli's own greetings/alerts
            # are never counted as user interests (mention-count feedback loop).
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM messages
                WHERE chat_id = ? AND id > ? AND role = 'user'
                ORDER BY id ASC
                LIMIT ?
                """,
                (chat_id, last_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_messages_analyzed(self, chat_id: int, last_msg_id: int) -> None:
        now_iso = _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO analysis_state (chat_id, last_analyzed_msg_id, last_analyzed_at)
                VALUES (?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    last_analyzed_msg_id = MAX(analysis_state.last_analyzed_msg_id, excluded.last_analyzed_msg_id),
                    last_analyzed_at = excluded.last_analyzed_at
                """,
                (chat_id, last_msg_id, now_iso),
            )

    def list_chats_with_messages(self) -> list[int]:
        with self._read_conn() as conn:
            rows = conn.execute("SELECT DISTINCT chat_id FROM messages").fetchall()
        return [int(row["chat_id"]) for row in rows]

    def get_last_message_timestamp(self, chat_id: int) -> datetime | None:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT created_at FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
        if not row or not row["created_at"]:
            return None
        try:
            dt = datetime.fromisoformat(row["created_at"].replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            return None

    # ---- Subscribers ----

    def upsert_subscriber(
        self,
        chat_id: int,
        *,
        city: str | None = None,
        timezone: str | None = None,
        enabled: bool | None = None,
        monitoring_enabled: bool | None = None,
    ) -> dict:
        existing = self.get_subscriber(chat_id)
        new_city = city if city is not None else (existing["city"] if existing else os.getenv("WEATHER_CITY", DEFAULT_CITY))
        new_tz = timezone if timezone is not None else (existing["timezone"] if existing else os.getenv("USER_TIMEZONE", DEFAULT_TIMEZONE))
        new_enabled = int(enabled) if enabled is not None else (int(existing["enabled"]) if existing else 1)
        new_monitoring = (
            int(monitoring_enabled)
            if monitoring_enabled is not None
            else (int(existing["monitoring_enabled"]) if existing else 1)
        )

        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO subscribers (chat_id, city, timezone, enabled, monitoring_enabled, updated_at)
                VALUES (?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    city = excluded.city,
                    timezone = excluded.timezone,
                    enabled = excluded.enabled,
                    monitoring_enabled = excluded.monitoring_enabled,
                    updated_at = datetime('now')
                """,
                (chat_id, new_city, new_tz, new_enabled, new_monitoring),
            )
        return {
            "chat_id": chat_id,
            "city": new_city,
            "timezone": new_tz,
            "enabled": bool(new_enabled),
            "monitoring_enabled": bool(new_monitoring),
        }

    def get_subscriber(self, chat_id: int) -> dict | None:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT chat_id, city, timezone, enabled, monitoring_enabled FROM subscribers WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "chat_id": row["chat_id"],
            "city": row["city"],
            "timezone": row["timezone"],
            "enabled": bool(row["enabled"]),
            "monitoring_enabled": bool(row["monitoring_enabled"]),
        }

    def is_monitoring_enabled(self, chat_id: int) -> bool:
        sub = self.get_subscriber(chat_id)
        return True if sub is None else bool(sub["monitoring_enabled"])

    def set_monitoring_enabled(self, chat_id: int, enabled: bool) -> dict:
        return self.upsert_subscriber(chat_id, monitoring_enabled=enabled)

    def list_active_subscribers(self) -> list[dict]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT chat_id, city, timezone, enabled, monitoring_enabled FROM subscribers WHERE enabled = 1"
            ).fetchall()
        return [
            {
                "chat_id": row["chat_id"],
                "city": row["city"],
                "timezone": row["timezone"],
                "enabled": bool(row["enabled"]),
                "monitoring_enabled": bool(row["monitoring_enabled"]),
            }
            for row in rows
        ]

    def disable_subscriber(self, chat_id: int) -> None:
        with self._write_conn() as conn:
            conn.execute(
                "UPDATE subscribers SET enabled = 0, updated_at = datetime('now') WHERE chat_id = ?",
                (chat_id,),
            )

    # ---- Notes ----

    def add_note(self, chat_id: int, title: str, content: str) -> int:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "INSERT INTO notes (chat_id, title, content) VALUES (?, ?, ?)",
                (chat_id, title.strip(), content.strip()),
            )
            return int(cursor.lastrowid)

    def list_notes(self, chat_id: int, limit: int = 20) -> list[dict]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT id, title, content, updated_at FROM notes WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
                (chat_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_note(self, chat_id: int, note_id: int) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "DELETE FROM notes WHERE chat_id = ? AND id = ?",
                (chat_id, note_id),
            )
            return cursor.rowcount > 0

    # ---- Todos ----

    def add_todo(self, chat_id: int, task: str) -> int:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "INSERT INTO todos (chat_id, task) VALUES (?, ?)",
                (chat_id, task.strip()),
            )
            return int(cursor.lastrowid)

    def list_todos(self, chat_id: int, include_done: bool = False) -> list[dict]:
        query = (
            "SELECT id, task, done, created_at FROM todos WHERE chat_id = ? ORDER BY done ASC, id DESC"
            if include_done
            else "SELECT id, task, done, created_at FROM todos WHERE chat_id = ? AND done = 0 ORDER BY id DESC"
        )
        with self._read_conn() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "done": bool(row["done"])} for row in rows]

    def complete_todo(self, chat_id: int, todo_id: int) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "UPDATE todos SET done = 1, completed_at = datetime('now') WHERE chat_id = ? AND id = ?",
                (chat_id, todo_id),
            )
            return cursor.rowcount > 0

    def delete_todo(self, chat_id: int, todo_id: int) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "DELETE FROM todos WHERE chat_id = ? AND id = ?",
                (chat_id, todo_id),
            )
            return cursor.rowcount > 0

    # ---- Long-term Facts (survive /clear) ----

    def upsert_fact(self, chat_id: int, key: str, value: str) -> dict:
        clean_key = key.strip().lower()
        clean_value = value.strip()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO facts (chat_id, key, value, updated_at)
                VALUES (?, ?, ?, datetime('now'))
                ON CONFLICT(chat_id, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = datetime('now')
                """,
                (chat_id, clean_key, clean_value),
            )
            row = conn.execute(
                "SELECT id, key, value, updated_at FROM facts WHERE chat_id = ? AND key = ?",
                (chat_id, clean_key),
            ).fetchone()
        return dict(row)

    def list_facts(self, chat_id: int) -> list[dict]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT id, key, value, updated_at FROM facts WHERE chat_id = ? ORDER BY key ASC",
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_fact(self, chat_id: int, *, fact_id: int | None = None, key: str | None = None) -> bool:
        with self._write_conn() as conn:
            if fact_id is not None:
                cursor = conn.execute(
                    "DELETE FROM facts WHERE chat_id = ? AND id = ?",
                    (chat_id, fact_id),
                )
            elif key is not None:
                cursor = conn.execute(
                    "DELETE FROM facts WHERE chat_id = ? AND LOWER(key) = LOWER(?)",
                    (chat_id, key.strip()),
                )
            else:
                return False
            return cursor.rowcount > 0

    # ---- Reminders & Scheduled Tasks ----

    def add_reminder(
        self,
        chat_id: int,
        message: str,
        schedule_type: str,
        schedule_value: str,
        next_run_at: str,
        *,
        kind: str = "plain",
        tz_name: str = DEFAULT_TIMEZONE,
    ) -> int:
        with self._write_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO reminders (chat_id, kind, message, schedule_type, schedule_value, timezone, next_run_at, active)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (chat_id, kind, message.strip(), schedule_type, schedule_value.strip(), tz_name, next_run_at),
            )
            return int(cursor.lastrowid)

    def list_reminders(self, chat_id: int, active_only: bool = True) -> list[dict]:
        query = (
            "SELECT * FROM reminders WHERE chat_id = ? AND active = 1 ORDER BY next_run_at ASC"
            if active_only
            else "SELECT * FROM reminders WHERE chat_id = ? ORDER BY active DESC, next_run_at ASC"
        )
        with self._read_conn() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def get_due_reminders(self, now_utc_iso: str | None = None) -> list[dict]:
        cutoff = now_utc_iso or _utc_now_iso()
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE active = 1 AND next_run_at <= ? ORDER BY next_run_at ASC",
                (cutoff,),
            ).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def update_reminder_run(self, reminder_id: int, *, next_run_at: str | None, active: bool) -> None:
        now_iso = _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                """
                UPDATE reminders
                SET last_run_at = ?, next_run_at = COALESCE(?, next_run_at), active = ?
                WHERE id = ?
                """,
                (now_iso, next_run_at, int(active), reminder_id),
            )

    def delete_reminder(self, chat_id: int, reminder_id: int) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "DELETE FROM reminders WHERE chat_id = ? AND id = ?",
                (chat_id, reminder_id),
            )
            return cursor.rowcount > 0

    # ---- Silent Interests, Personality Traits, Seen & Queued Alerts ----

    def upsert_interest(
        self,
        chat_id: int,
        category: str,
        name: str,
        query: str | None = None,
        notes: str = "",
        *,
        increment_mention: bool = True,
        mentioned_at: str | None = None,
    ) -> dict:
        cat = category.strip().lower()
        if cat not in {"topic", "interest", "place", "event"}:
            cat = "interest"
        clean_name = name.strip()
        clean_query = (query or clean_name).strip()
        mention_ts = mentioned_at or _utc_now_iso()
        inc = 1 if increment_mention else 0
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO interests (
                    chat_id, category, name, query, notes, active,
                    mention_count, last_mentioned_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 1, 1, ?, datetime('now'))
                ON CONFLICT(chat_id, category, name) DO UPDATE SET
                    query = excluded.query,
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE interests.notes END,
                    mention_count = interests.mention_count + ?,
                    last_mentioned_at = excluded.last_mentioned_at,
                    updated_at = datetime('now')
                """,
                (chat_id, cat, clean_name, clean_query, notes.strip(), mention_ts, inc),
            )
            row = conn.execute(
                """
                SELECT id, category, name, query, notes, active,
                       last_alerted_at, mention_count, last_mentioned_at
                FROM interests
                WHERE chat_id = ? AND category = ? AND name = ?
                """,
                (chat_id, cat, clean_name),
            ).fetchone()
        return {**dict(row), "active": bool(row["active"])}

    def list_interests(self, chat_id: int, active_only: bool = True) -> list[dict]:
        cols = "id, category, name, query, notes, active, last_alerted_at, mention_count, last_mentioned_at"
        query = (
            f"SELECT {cols} FROM interests WHERE chat_id = ? AND active = 1 ORDER BY updated_at DESC"
            if active_only
            else f"SELECT {cols} FROM interests WHERE chat_id = ? ORDER BY active DESC, updated_at DESC"
        )
        with self._read_conn() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def record_interest_alerted(
        self,
        interest_id: int,
        *,
        alerted_at: str | None = None,
    ) -> None:
        ts = alerted_at or _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                "UPDATE interests SET last_alerted_at = ?, updated_at = datetime('now') WHERE id = ?",
                (ts, interest_id),
            )

    def set_interest_active(
        self,
        chat_id: int,
        *,
        interest_id: int | None = None,
        name: str | None = None,
        active: bool,
    ) -> bool:
        with self._write_conn() as conn:
            if interest_id is not None:
                cursor = conn.execute(
                    "UPDATE interests SET active = ?, updated_at = datetime('now') WHERE chat_id = ? AND id = ?",
                    (int(active), chat_id, interest_id),
                )
            elif name is not None:
                cursor = conn.execute(
                    "UPDATE interests SET active = ?, updated_at = datetime('now') WHERE chat_id = ? AND LOWER(name) LIKE LOWER(?)",
                    (int(active), chat_id, f"%{name.strip()}%"),
                )
            else:
                return False
            return cursor.rowcount > 0

    def delete_interest(self, chat_id: int, interest_id: int) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "DELETE FROM interests WHERE chat_id = ? AND id = ?",
                (chat_id, interest_id),
            )
            return cursor.rowcount > 0

    def list_chats_with_active_interests(self) -> list[int]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT chat_id FROM interests WHERE active = 1"
            ).fetchall()
        return [int(row["chat_id"]) for row in rows]

    def upsert_personality_trait(self, chat_id: int, trait: str, detail: str = "") -> dict:
        clean_trait = trait.strip()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO personality_traits (chat_id, trait, detail, updated_at)
                VALUES (?, ?, ?, datetime('now'))
                ON CONFLICT(chat_id, trait) DO UPDATE SET
                    detail = CASE WHEN excluded.detail != '' THEN excluded.detail ELSE personality_traits.detail END,
                    updated_at = datetime('now')
                """,
                (chat_id, clean_trait, detail.strip()),
            )
            row = conn.execute(
                "SELECT id, trait, detail FROM personality_traits WHERE chat_id = ? AND trait = ?",
                (chat_id, clean_trait),
            ).fetchone()
        return dict(row)

    def list_personality_traits(self, chat_id: int) -> list[dict]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT id, trait, detail FROM personality_traits WHERE chat_id = ? ORDER BY updated_at DESC",
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def has_seen_alert(self, chat_id: int, item_hash: str) -> bool:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM seen_alerts WHERE chat_id = ? AND item_hash = ?",
                (chat_id, item_hash),
            ).fetchone()
        return row is not None

    def mark_alert_seen(
        self,
        chat_id: int,
        item_hash: str,
        title: str,
        url: str = "",
        *,
        seen_at: str | None = None,
    ) -> None:
        ts = seen_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO seen_alerts (chat_id, item_hash, title, url, seen_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, item_hash, title.strip(), url.strip(), ts),
            )

    def list_recent_seen_alerts(
        self,
        chat_id: int,
        *,
        days: int = 7,
        now_utc: datetime | None = None,
    ) -> list[dict]:
        ref = now_utc or datetime.now(timezone.utc)
        cutoff_sql = (ref - timedelta(days=max(1, days))).strftime("%Y-%m-%d %H:%M:%S")
        cutoff_iso = (ref - timedelta(days=max(1, days))).replace(microsecond=0).isoformat()
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT item_hash, title, url, seen_at
                FROM seen_alerts
                WHERE chat_id = ?
                ORDER BY seen_at DESC
                LIMIT 500
                """,
                (chat_id,),
            ).fetchall()
        recent: list[dict] = []
        for row in rows:
            raw_ts = str(row["seen_at"] or "")
            if raw_ts >= cutoff_sql or raw_ts >= cutoff_iso:
                recent.append(dict(row))
        return recent

    def record_alert_delivered(
        self,
        chat_id: int,
        item_hash: str,
        *,
        interest_id: int | None = None,
        delivered_at: str | None = None,
    ) -> None:
        ts = delivered_at or _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO alert_delivery_log (chat_id, item_hash, interest_id, delivered_at)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, item_hash, interest_id, ts),
            )

    def count_alerts_delivered_today(
        self,
        chat_id: int,
        *,
        day_prefix: str | None = None,
        now_utc: datetime | None = None,
    ) -> int:
        ref = now_utc or datetime.now(timezone.utc)
        prefix = day_prefix or ref.strftime("%Y-%m-%d")
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM alert_delivery_log
                WHERE chat_id = ? AND delivered_at LIKE ?
                """,
                (chat_id, f"{prefix}%"),
            ).fetchone()
        return int(row[0])

    def queue_alerts(self, chat_id: int, alerts: list[dict]) -> int:
        if not alerts:
            return 0
        with self._write_conn() as conn:
            conn.executemany(
                """
                INSERT INTO queued_alerts (chat_id, category, interest, title, url, snippet, interest_id, item_hash, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chat_id,
                        a.get("category", "interest"),
                        a.get("interest", ""),
                        a.get("title", ""),
                        a.get("url", ""),
                        a.get("snippet", ""),
                        a.get("interest_id"),
                        a.get("item_hash", ""),
                        a.get("summary", ""),
                    )
                    for a in alerts
                ],
            )
            return len(alerts)

    def peek_queued_alerts(self, chat_id: int, *, limit: int | None = None) -> list[dict]:
        sql = (
            "SELECT id, category, interest, title, url, snippet, interest_id, item_hash, summary "
            "FROM queued_alerts WHERE chat_id = ? ORDER BY id ASC"
        )
        params: list = [chat_id]
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(limit)
        with self._read_conn() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def delete_queued_alerts(self, chat_id: int, alert_ids: list[int]) -> int:
        if not alert_ids:
            return 0
        placeholders = ",".join("?" for _ in alert_ids)
        with self._write_conn() as conn:
            cursor = conn.execute(
                f"DELETE FROM queued_alerts WHERE chat_id = ? AND id IN ({placeholders})",
                (chat_id, *alert_ids),
            )
            return cursor.rowcount

    def pop_queued_alerts(self, chat_id: int) -> list[dict]:
        with self._write_conn() as conn:
            rows = conn.execute(
                "SELECT id, category, interest, title, url, snippet, interest_id, item_hash, summary "
                "FROM queued_alerts WHERE chat_id = ? ORDER BY id ASC",
                (chat_id,),
            ).fetchall()
            if rows:
                conn.execute("DELETE FROM queued_alerts WHERE chat_id = ?", (chat_id,))
        return [dict(row) for row in rows]

    def list_chats_with_queued_alerts(self) -> list[int]:
        with self._read_conn() as conn:
            rows = conn.execute("SELECT DISTINCT chat_id FROM queued_alerts").fetchall()
        return [int(row["chat_id"]) for row in rows]

    def reset_inferred_profile(self, chat_id: int) -> dict[str, int]:
        """Purge silently inferred interests, personality traits, seen alerts, queued alerts, and delivery logs."""
        with self._write_conn() as conn:
            interests_deleted = conn.execute("DELETE FROM interests WHERE chat_id = ?", (chat_id,)).rowcount
            traits_deleted = conn.execute("DELETE FROM personality_traits WHERE chat_id = ?", (chat_id,)).rowcount
            seen_deleted = conn.execute("DELETE FROM seen_alerts WHERE chat_id = ?", (chat_id,)).rowcount
            queued_deleted = conn.execute("DELETE FROM queued_alerts WHERE chat_id = ?", (chat_id,)).rowcount
            conn.execute("DELETE FROM alert_delivery_log WHERE chat_id = ?", (chat_id,))
            # Mark the existing transcript as analyzed so the inferred profile is not
            # immediately re-extracted from old messages; only future messages count.
            conn.execute(
                "INSERT INTO analysis_state (chat_id, last_analyzed_msg_id, last_analyzed_at) "
                "VALUES (?, COALESCE((SELECT MAX(id) FROM messages WHERE chat_id = ?), 0), NULL) "
                "ON CONFLICT(chat_id) DO UPDATE SET "
                "last_analyzed_msg_id = MAX(analysis_state.last_analyzed_msg_id, excluded.last_analyzed_msg_id), "
                "last_analyzed_at = NULL",
                (chat_id, chat_id),
            )
        return {
            "interests": interests_deleted,
            "personality_traits": traits_deleted,
            "seen_alerts": seen_deleted,
            "queued_alerts": queued_deleted,
        }

    def export_chat_data(self, chat_id: int) -> dict:
        """Export a chat's personal memory, settings, persona, initiative, and inferred profile as JSON-ready dict."""
        return {
            "exported_at": _utc_now_iso(),
            "chat_id": chat_id,
            "subscriber": self.get_subscriber(chat_id),
            "facts": self.list_facts(chat_id),
            "notes": self.list_notes(chat_id, limit=1000),
            "todos": self.list_todos(chat_id, include_done=True),
            "reminders": self.list_reminders(chat_id, active_only=False),
            "interests": self.list_interests(chat_id, active_only=False),
            "personality_traits": self.list_personality_traits(chat_id),
            "persona": self.get_persona_state(chat_id),
            "persona_days_count": self.count_persona_days(chat_id),
            "initiative": self.get_initiative_settings(chat_id),
            "outbox_summary": self.get_outbox_stats(chat_id=chat_id),
        }

    # ---- Pending Confirmation Actions ----

    def create_pending_action(
        self,
        chat_id: int,
        tool_name: str,
        args: dict,
        summary: str,
        *,
        ttl_seconds: int = 600,
    ) -> dict:
        token = uuid.uuid4().hex[:16]
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).replace(microsecond=0).isoformat()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO pending_actions (token, chat_id, tool_name, args_json, summary, status, expires_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (token, chat_id, tool_name, json.dumps(args), summary, expires_at),
            )
        return {
            "token": token,
            "chat_id": chat_id,
            "tool_name": tool_name,
            "args": args,
            "summary": summary,
            "status": "pending",
            "expires_at": expires_at,
        }

    def get_pending_action(self, token: str) -> dict | None:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM pending_actions WHERE token = ?",
                (token,),
            ).fetchone()
        if not row:
            return None
        return {
            "token": row["token"],
            "chat_id": row["chat_id"],
            "tool_name": row["tool_name"],
            "args": json.loads(row["args_json"]),
            "summary": row["summary"],
            "status": row["status"],
            "expires_at": row["expires_at"],
        }

    def resolve_pending_action(self, token: str, status: str) -> bool:
        with self._write_conn() as conn:
            cursor = conn.execute(
                "UPDATE pending_actions SET status = ? WHERE token = ? AND status = 'pending'",
                (status, token),
            )
            return cursor.rowcount > 0

    # ---- Outbox (idempotent outbound delivery) ----

    def enqueue_outbox_message(
        self,
        chat_id: int,
        idempotency_key: str,
        message_text: str,
        message_kind: str = "chat",
        *,
        max_attempts: int = 3,
    ) -> dict:
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO message_outbox (chat_id, idempotency_key, message_text, message_kind, max_attempts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, idempotency_key, message_text, message_kind, max(1, max_attempts)),
            )
            row = conn.execute(
                "SELECT * FROM message_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return dict(row)

    def mark_outbox_attempt(self, outbox_id: int) -> None:
        with self._write_conn() as conn:
            conn.execute(
                "UPDATE message_outbox SET attempts = attempts + 1 WHERE id = ?",
                (outbox_id,),
            )

    def mark_outbox_sent(self, outbox_id: int, telegram_message_id: int | None = None) -> None:
        now_iso = _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                """
                UPDATE message_outbox
                SET status = 'sent', telegram_message_id = COALESCE(?, telegram_message_id),
                    sent_at = ?, last_error = NULL
                WHERE id = ?
                """,
                (telegram_message_id, now_iso, outbox_id),
            )

    def mark_outbox_failed(self, outbox_id: int, error: str, *, terminal: bool = False) -> None:
        with self._write_conn() as conn:
            if terminal:
                conn.execute(
                    "UPDATE message_outbox SET status = 'failed', last_error = ? WHERE id = ?",
                    (error[:300], outbox_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE message_outbox
                    SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                        last_error = ?
                    WHERE id = ?
                    """,
                    (error[:300], outbox_id),
                )

    def get_outbox_stats(self, *, chat_id: int | None = None) -> dict[str, int]:
        with self._read_conn() as conn:
            if chat_id is not None:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM message_outbox WHERE chat_id = ? GROUP BY status",
                    (chat_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM message_outbox GROUP BY status"
                ).fetchall()
        counts = {"pending": 0, "sent": 0, "failed": 0}
        for row in rows:
            counts[str(row["status"])] = int(row["cnt"])
        return counts

    # ---- Persistent Scheduler Jobs with Atomic Lease ----

    def ensure_scheduler_job(
        self,
        job_key: str,
        job_type: str,
        due_at: str,
        *,
        chat_id: int | None = None,
    ) -> dict:
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO scheduler_jobs (job_key, job_type, chat_id, due_at, status)
                VALUES (?, ?, ?, ?, 'pending')
                """,
                (job_key, job_type, chat_id, due_at),
            )
            row = conn.execute(
                "SELECT * FROM scheduler_jobs WHERE job_key = ?",
                (job_key,),
            ).fetchone()
        return dict(row)

    def claim_scheduler_job(
        self,
        job_key: str,
        owner_id: str,
        *,
        lease_seconds: int = 120,
        now_utc: datetime | None = None,
    ) -> bool:
        """Atomically claim a pending job or reclaim one whose lease has expired."""
        now = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0)
        now_iso = now.isoformat()
        lease_iso = (now + timedelta(seconds=max(10, lease_seconds))).isoformat()
        with self._write_conn() as conn:
            cursor = conn.execute(
                """
                UPDATE scheduler_jobs
                SET status = 'claimed',
                    owner_id = ?,
                    lease_until = ?,
                    attempts = attempts + 1,
                    updated_at = ?
                WHERE job_key = ?
                  AND (
                      status = 'pending'
                      OR (status = 'claimed' AND lease_until IS NOT NULL AND lease_until <= ?)
                  )
                """,
                (owner_id, lease_iso, now_iso, job_key, now_iso),
            )
            return cursor.rowcount > 0

    def complete_scheduler_job(self, job_key: str, *, owner_id: str | None = None) -> None:
        now_iso = _utc_now_iso()
        with self._write_conn() as conn:
            if owner_id:
                conn.execute(
                    """
                    UPDATE scheduler_jobs
                    SET status = 'completed', completed_at = ?, lease_until = NULL,
                        last_error = NULL, updated_at = ?
                    WHERE job_key = ? AND owner_id = ?
                    """,
                    (now_iso, now_iso, job_key, owner_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE scheduler_jobs
                    SET status = 'completed', completed_at = ?, lease_until = NULL,
                        last_error = NULL, updated_at = ?
                    WHERE job_key = ?
                    """,
                    (now_iso, now_iso, job_key),
                )

    def fail_scheduler_job(self, job_key: str, error: str, *, terminal: bool = True) -> None:
        now_iso = _utc_now_iso()
        new_status = "failed" if terminal else "pending"
        with self._write_conn() as conn:
            conn.execute(
                """
                UPDATE scheduler_jobs
                SET status = ?, lease_until = NULL, last_error = ?, updated_at = ?
                WHERE job_key = ?
                """,
                (new_status, error[:300], now_iso, job_key),
            )

    def get_scheduler_job_counts(self) -> dict[str, int]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM scheduler_jobs GROUP BY status"
            ).fetchall()
        counts = {"pending": 0, "claimed": 0, "completed": 0, "failed": 0}
        for row in rows:
            counts[str(row["status"])] = int(row["cnt"])
        return counts

    # ---- Unified Persona State & Progression ----

    def get_persona_state(self, chat_id: int) -> dict:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM persona_state WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        if not row:
            return {
                "chat_id": chat_id,
                "user_name": None,
                "preferred_tone": None,
                "playful_opt_in": False,
                "enabled": None,
                "stage_override": None,
            }
        return {
            "chat_id": int(row["chat_id"]),
            "user_name": row["user_name"],
            "preferred_tone": row["preferred_tone"],
            "playful_opt_in": bool(row["playful_opt_in"]),
            "enabled": None if row["enabled"] is None else bool(row["enabled"]),
            "stage_override": row["stage_override"],
        }

    def update_persona_state(
        self,
        chat_id: int,
        *,
        user_name: str | None = None,
        preferred_tone: str | None = None,
        playful_opt_in: bool | None = None,
        enabled: bool | None = None,
        stage_override: int | None = None,
    ) -> dict:
        current = self.get_persona_state(chat_id)
        new_name = user_name if user_name is not None else current["user_name"]
        new_tone = preferred_tone if preferred_tone is not None else current["preferred_tone"]
        new_playful = int(playful_opt_in if playful_opt_in is not None else current["playful_opt_in"])
        new_enabled = current["enabled"] if enabled is None else enabled
        new_enabled_db = None if new_enabled is None else int(new_enabled)
        new_override = stage_override if stage_override is not None else current["stage_override"]
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO persona_state (chat_id, user_name, preferred_tone, playful_opt_in, enabled, stage_override, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    user_name = excluded.user_name,
                    preferred_tone = excluded.preferred_tone,
                    playful_opt_in = excluded.playful_opt_in,
                    enabled = excluded.enabled,
                    stage_override = excluded.stage_override,
                    updated_at = datetime('now')
                """,
                (chat_id, new_name, new_tone, new_playful, new_enabled_db, new_override),
            )
        return self.get_persona_state(chat_id)

    def record_persona_day(self, chat_id: int, day_iso: str, *, signal_type: str = "chat") -> None:
        with self._write_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO persona_days (chat_id, day, signal_type) VALUES (?, ?, ?)",
                (chat_id, day_iso, signal_type),
            )

    def count_persona_days(self, chat_id: int) -> int:
        with self._read_conn() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM persona_days WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()[0]
            )

    def reset_persona_state(self, chat_id: int) -> dict[str, int]:
        with self._write_conn() as conn:
            days_del = conn.execute("DELETE FROM persona_days WHERE chat_id = ?", (chat_id,)).rowcount
            state_del = conn.execute("DELETE FROM persona_state WHERE chat_id = ?", (chat_id,)).rowcount
        return {"persona_days": days_del, "persona_state": state_del}

    def migrate_legacy_persona_db(self, legacy_path: str | Path) -> int:
        """One-time safe import of legacy juli_persona.db rows into main DB."""
        path = Path(legacy_path)
        if not path.exists() or path.resolve() == self.db_path.resolve():
            return 0
        imported = 0
        src = sqlite3.connect(path, timeout=5.0)
        try:
            tables = {
                row[0]
                for row in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "names" in tables:
                for chat_id, name in src.execute("SELECT chat_id, name FROM names").fetchall():
                    current = self.get_persona_state(int(chat_id))
                    if not current["user_name"] and name:
                        self.update_persona_state(int(chat_id), user_name=str(name))
                        imported += 1
            if "days" in tables:
                with self._write_conn() as conn:
                    for chat_id, day in src.execute("SELECT chat_id, day FROM days").fetchall():
                        cur = conn.execute(
                            "INSERT OR IGNORE INTO persona_days (chat_id, day, signal_type) VALUES (?, ?, 'legacy')",
                            (int(chat_id), str(day)),
                        )
                        imported += cur.rowcount
        finally:
            src.close()
        return imported

    # ---- Proactive Initiative Settings & Audit Log ----

    def get_initiative_settings(self, chat_id: int, *, default_enabled: bool = False) -> dict:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM initiative_settings WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        if not row:
            return {
                "chat_id": chat_id,
                "enabled": default_enabled,
                "frequency": "normal",
                "unanswered_count": 0,
                "last_sent_at": None,
                "last_reply_at": None,
            }
        return {
            "chat_id": int(row["chat_id"]),
            "enabled": bool(row["enabled"]),
            "frequency": str(row["frequency"]),
            "unanswered_count": int(row["unanswered_count"]),
            "last_sent_at": row["last_sent_at"],
            "last_reply_at": row["last_reply_at"],
        }

    def set_initiative_enabled(self, chat_id: int, enabled: bool) -> dict:
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO initiative_settings (chat_id, enabled, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    enabled = excluded.enabled,
                    updated_at = datetime('now')
                """,
                (chat_id, int(enabled)),
            )
        return self.get_initiative_settings(chat_id)

    def set_initiative_frequency(self, chat_id: int, frequency: str) -> dict:
        clean = frequency.strip().lower()
        if clean not in {"low", "normal"}:
            raise ValueError("Frequency must be 'low' or 'normal'.")
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO initiative_settings (chat_id, frequency, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    frequency = excluded.frequency,
                    updated_at = datetime('now')
                """,
                (chat_id, clean),
            )
        return self.get_initiative_settings(chat_id)

    def record_user_reply_for_initiative(self, chat_id: int) -> None:
        now_iso = _utc_now_iso()
        with self._write_conn() as conn:
            conn.execute(
                """
                INSERT INTO initiative_settings (chat_id, unanswered_count, last_reply_at, updated_at)
                VALUES (?, 0, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    unanswered_count = 0,
                    last_reply_at = excluded.last_reply_at,
                    updated_at = datetime('now')
                """,
                (chat_id, now_iso),
            )

    def list_initiative_opted_in_chats(self) -> list[int]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT chat_id FROM initiative_settings WHERE enabled = 1"
            ).fetchall()
        return [int(row["chat_id"]) for row in rows]

    def has_initiative_candidate(self, candidate_key: str) -> bool:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM initiative_log WHERE candidate_key = ?",
                (candidate_key,),
            ).fetchone()
        return row is not None

    def count_initiative_sent_today(self, *, chat_id: int | None = None, day_prefix: str | None = None) -> int:
        prefix = day_prefix or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._read_conn() as conn:
            if chat_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) FROM initiative_log WHERE chat_id = ? AND status = 'sent' AND sent_at LIKE ?",
                    (chat_id, f"{prefix}%"),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM initiative_log WHERE status = 'sent' AND sent_at LIKE ?",
                    (f"{prefix}%",),
                ).fetchone()
        return int(row[0])

    def reserve_initiative_slot(
        self,
        chat_id: int,
        candidate_key: str,
        source: str,
        summary: str,
        *,
        max_per_day: int = 2,
        min_gap_hours: float = 6.0,
        max_unanswered: int = 1,
        now_utc: datetime | None = None,
        day_prefix: str | None = None,
    ) -> tuple[bool, str]:
        """Atomically verify consent/caps/gap/unanswered/dedup and reserve an initiative delivery."""
        now = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0)
        prefix = day_prefix or now.strftime("%Y-%m-%d")
        with self._write_conn() as conn:
            settings = conn.execute(
                "SELECT enabled, frequency, unanswered_count, last_sent_at FROM initiative_settings WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if not settings or not bool(settings["enabled"]):
                return False, "not_opted_in"

            freq = str(settings["frequency"] or "normal")
            effective_cap = 1 if freq == "low" else max_per_day
            effective_gap = max(min_gap_hours, 12.0) if freq == "low" else min_gap_hours

            if int(settings["unanswered_count"]) >= max_unanswered:
                return False, "unanswered_limit"

            last_sent_raw = settings["last_sent_at"]
            if last_sent_raw:
                try:
                    last_dt = datetime.fromisoformat(str(last_sent_raw).replace("Z", "+00:00"))
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=timezone.utc)
                    if (now - last_dt).total_seconds() < effective_gap * 3600.0:
                        return False, "min_gap"
                except ValueError:
                    pass

            sent_today = int(
                conn.execute(
                    "SELECT COUNT(*) FROM initiative_log WHERE chat_id = ? AND status = 'sent' AND sent_at LIKE ?",
                    (chat_id, f"{prefix}%"),
                ).fetchone()[0]
            )
            if sent_today >= effective_cap:
                return False, "daily_cap"

            dup = conn.execute(
                "SELECT 1 FROM initiative_log WHERE candidate_key = ?",
                (candidate_key,),
            ).fetchone()
            if dup:
                return False, "duplicate"

            conn.execute(
                """
                INSERT INTO initiative_log (chat_id, candidate_key, source, summary, status)
                VALUES (?, ?, ?, ?, 'reserved')
                """,
                (chat_id, candidate_key, source, summary[:240]),
            )
        return True, "reserved"

    def finalize_initiative_delivery(
        self,
        chat_id: int,
        candidate_key: str,
        *,
        sent: bool,
        error: str = "",
        now_utc: datetime | None = None,
    ) -> None:
        now_iso = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
        with self._write_conn() as conn:
            if sent:
                conn.execute(
                    "UPDATE initiative_log SET status = 'sent', sent_at = ?, skip_reason = NULL WHERE candidate_key = ?",
                    (now_iso, candidate_key),
                )
                conn.execute(
                    """
                    INSERT INTO initiative_settings (chat_id, unanswered_count, last_sent_at, updated_at)
                    VALUES (?, 1, ?, datetime('now'))
                    ON CONFLICT(chat_id) DO UPDATE SET
                        unanswered_count = unanswered_count + 1,
                        last_sent_at = excluded.last_sent_at,
                        updated_at = datetime('now')
                    """,
                    (chat_id, now_iso),
                )
            else:
                conn.execute(
                    "UPDATE initiative_log SET status = 'failed', skip_reason = ? WHERE candidate_key = ?",
                    (error[:240], candidate_key),
                )

    # ---- Retention Cleanup ----

    def prune_old_records(self, *, message_days: int = 90, outbox_days: int = 14) -> dict[str, int]:
        msg_cutoff = (datetime.now(timezone.utc) - timedelta(days=max(7, message_days))).strftime("%Y-%m-%d %H:%M:%S")
        out_cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, outbox_days))).strftime("%Y-%m-%d %H:%M:%S")
        with self._write_conn() as conn:
            outbox_deleted = conn.execute(
                "DELETE FROM message_outbox WHERE status IN ('sent', 'failed') AND created_at < ?",
                (out_cutoff,),
            ).rowcount
            jobs_deleted = conn.execute(
                "DELETE FROM scheduler_jobs WHERE status IN ('completed', 'failed') AND updated_at < ?",
                (out_cutoff,),
            ).rowcount
            messages_deleted = conn.execute(
                "DELETE FROM messages WHERE created_at < ?",
                (msg_cutoff,),
            ).rowcount
        return {
            "outbox": outbox_deleted,
            "scheduler_jobs": jobs_deleted,
            "messages": messages_deleted,
        }
