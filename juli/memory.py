from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from juli.config import DEFAULT_CITY, DEFAULT_TIMEZONE

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "conversations.db"


class ConversationMemory:
    """SQLite-backed conversation history and greeting subscriber preferences per chat_id."""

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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_chat_id_id
                ON messages (chat_id, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS subscribers (
                    chat_id INTEGER PRIMARY KEY,
                    city TEXT NOT NULL DEFAULT 'New Delhi',
                    timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )

    def add_message(self, chat_id: int, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, role, content),
            )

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
        # Reverse so messages are returned in chronological order.
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def clear_history(self, chat_id: int) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            return cursor.rowcount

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
