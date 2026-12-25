from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from juli.config import DEFAULT_CITY, DEFAULT_TIMEZONE

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "conversations.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ConversationMemory:
    """SQLite-backed store for chat history, subscribers, notes, todos, facts, reminders, interests, and confirmations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.getenv("DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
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

    # ---- Messages (chat history) ----

    def add_message(self, chat_id: int, role: str, content: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, role, content),
            )
            return int(cursor.lastrowid)

    def get_history(self, chat_id: int, limit: int = 20) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def clear_history(self, chat_id: int) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            conn.execute(
                "INSERT INTO analysis_state (chat_id, last_analyzed_msg_id, last_analyzed_at) "
                "VALUES (?, 0, NULL) "
                "ON CONFLICT(chat_id) DO UPDATE SET last_analyzed_msg_id = 0",
                (chat_id,),
            )
            return cursor.rowcount

    def get_unanalyzed_messages(self, chat_id: int, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            state = conn.execute(
                "SELECT last_analyzed_msg_id FROM analysis_state WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            last_id = int(state["last_analyzed_msg_id"]) if state else 0
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM messages
                WHERE chat_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (chat_id, last_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_messages_analyzed(self, chat_id: int, last_msg_id: int) -> None:
        now_iso = _utc_now_iso()
        with self._connect() as conn:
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
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT chat_id FROM messages").fetchall()
        return [int(row["chat_id"]) for row in rows]

    def get_last_message_timestamp(self, chat_id: int) -> datetime | None:
        with self._connect() as conn:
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
    ) -> dict:
        existing = self.get_subscriber(chat_id)
        new_city = city if city is not None else (existing["city"] if existing else os.getenv("WEATHER_CITY", DEFAULT_CITY))
        new_tz = timezone if timezone is not None else (existing["timezone"] if existing else os.getenv("USER_TIMEZONE", DEFAULT_TIMEZONE))
        new_enabled = int(enabled) if enabled is not None else (int(existing["enabled"]) if existing else 1)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO subscribers (chat_id, city, timezone, enabled, updated_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(chat_id) DO UPDATE SET
                    city = excluded.city,
                    timezone = excluded.timezone,
                    enabled = excluded.enabled,
                    updated_at = datetime('now')
                """,
                (chat_id, new_city, new_tz, new_enabled),
            )
        return {
            "chat_id": chat_id,
            "city": new_city,
            "timezone": new_tz,
            "enabled": bool(new_enabled),
        }

    def get_subscriber(self, chat_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT chat_id, city, timezone, enabled FROM subscribers WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "chat_id": row["chat_id"],
            "city": row["city"],
            "timezone": row["timezone"],
            "enabled": bool(row["enabled"]),
        }

    def list_active_subscribers(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chat_id, city, timezone, enabled FROM subscribers WHERE enabled = 1"
            ).fetchall()
        return [
            {
                "chat_id": row["chat_id"],
                "city": row["city"],
                "timezone": row["timezone"],
                "enabled": bool(row["enabled"]),
            }
            for row in rows
        ]

    def disable_subscriber(self, chat_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE subscribers SET enabled = 0, updated_at = datetime('now') WHERE chat_id = ?",
                (chat_id,),
            )

    # ---- Notes ----

    def add_note(self, chat_id: int, title: str, content: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO notes (chat_id, title, content) VALUES (?, ?, ?)",
                (chat_id, title.strip(), content.strip()),
            )
            return int(cursor.lastrowid)

    def list_notes(self, chat_id: int, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, content, updated_at FROM notes WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
                (chat_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_note(self, chat_id: int, note_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM notes WHERE chat_id = ? AND id = ?",
                (chat_id, note_id),
            )
            return cursor.rowcount > 0

    # ---- Todos ----

    def add_todo(self, chat_id: int, task: str) -> int:
        with self._connect() as conn:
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
        with self._connect() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "done": bool(row["done"])} for row in rows]

    def complete_todo(self, chat_id: int, todo_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE todos SET done = 1, completed_at = datetime('now') WHERE chat_id = ? AND id = ?",
                (chat_id, todo_id),
            )
            return cursor.rowcount > 0

    def delete_todo(self, chat_id: int, todo_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM todos WHERE chat_id = ? AND id = ?",
                (chat_id, todo_id),
            )
            return cursor.rowcount > 0

    # ---- Long-term Facts (survive /clear) ----

    def upsert_fact(self, chat_id: int, key: str, value: str) -> dict:
        clean_key = key.strip().lower()
        clean_value = value.strip()
        with self._connect() as conn:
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
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, key, value, updated_at FROM facts WHERE chat_id = ? ORDER BY key ASC",
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_fact(self, chat_id: int, *, fact_id: int | None = None, key: str | None = None) -> bool:
        with self._connect() as conn:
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
        with self._connect() as conn:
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
        with self._connect() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def get_due_reminders(self, now_utc_iso: str | None = None) -> list[dict]:
        cutoff = now_utc_iso or _utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE active = 1 AND next_run_at <= ? ORDER BY next_run_at ASC",
                (cutoff,),
            ).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def update_reminder_run(self, reminder_id: int, *, next_run_at: str | None, active: bool) -> None:
        now_iso = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE reminders
                SET last_run_at = ?, next_run_at = COALESCE(?, next_run_at), active = ?
                WHERE id = ?
                """,
                (now_iso, next_run_at, int(active), reminder_id),
            )

    def delete_reminder(self, chat_id: int, reminder_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM reminders WHERE chat_id = ? AND id = ?",
                (chat_id, reminder_id),
            )
            return cursor.rowcount > 0

    # ---- Silent Interests, Personality Traits & Seen Alerts (survive /clear) ----

    def upsert_interest(
        self,
        chat_id: int,
        category: str,
        name: str,
        query: str | None = None,
        notes: str = "",
    ) -> dict:
        cat = category.strip().lower()
        if cat not in {"topic", "interest", "place", "event"}:
            cat = "interest"
        clean_name = name.strip()
        clean_query = (query or clean_name).strip()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interests (chat_id, category, name, query, notes, active, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, datetime('now'))
                ON CONFLICT(chat_id, category, name) DO UPDATE SET
                    query = excluded.query,
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE interests.notes END,
                    updated_at = datetime('now')
                """,
                (chat_id, cat, clean_name, clean_query, notes.strip()),
            )
            row = conn.execute(
                "SELECT id, category, name, query, notes, active FROM interests WHERE chat_id = ? AND category = ? AND name = ?",
                (chat_id, cat, clean_name),
            ).fetchone()
        return {**dict(row), "active": bool(row["active"])}

    def list_interests(self, chat_id: int, active_only: bool = True) -> list[dict]:
        query = (
            "SELECT id, category, name, query, notes, active FROM interests WHERE chat_id = ? AND active = 1 ORDER BY updated_at DESC"
            if active_only
            else "SELECT id, category, name, query, notes, active FROM interests WHERE chat_id = ? ORDER BY active DESC, updated_at DESC"
        )
        with self._connect() as conn:
            rows = conn.execute(query, (chat_id,)).fetchall()
        return [{**dict(row), "active": bool(row["active"])} for row in rows]

    def set_interest_active(self, chat_id: int, *, interest_id: int | None = None, name: str | None = None, active: bool) -> bool:
        with self._connect() as conn:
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
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM interests WHERE chat_id = ? AND id = ?",
                (chat_id, interest_id),
            )
            return cursor.rowcount > 0

    def list_chats_with_active_interests(self) -> list[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT chat_id FROM interests WHERE active = 1"
            ).fetchall()
        return [int(row["chat_id"]) for row in rows]

    def upsert_personality_trait(self, chat_id: int, trait: str, detail: str = "") -> dict:
        clean_trait = trait.strip()
        with self._connect() as conn:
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
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, trait, detail FROM personality_traits WHERE chat_id = ? ORDER BY updated_at DESC",
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def has_seen_alert(self, chat_id: int, item_hash: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM seen_alerts WHERE chat_id = ? AND item_hash = ?",
                (chat_id, item_hash),
            ).fetchone()
        return row is not None

    def mark_alert_seen(self, chat_id: int, item_hash: str, title: str, url: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO seen_alerts (chat_id, item_hash, title, url)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, item_hash, title.strip(), url.strip()),
            )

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
        with self._connect() as conn:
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
        with self._connect() as conn:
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
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE pending_actions SET status = ? WHERE token = ? AND status = 'pending'",
                (status, token),
            )
            return cursor.rowcount > 0
