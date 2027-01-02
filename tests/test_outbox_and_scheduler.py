from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

from telegram.error import Forbidden, TimedOut

from juli.config import BotConfig
from juli.memory import CURRENT_SCHEMA_VERSION, ConversationMemory
from juli.scheduler import _is_greeting_due_in_window, deliver_with_outbox


def _make_config(**overrides) -> BotConfig:
    defaults = dict(
        bot_token="test-token",
        ai_api_key="test-key",
        ai_base_url="https://api.kitani.ai/v1",
        ai_model="test-model",
        ai_models=("test-model",),
        system_prompt="You are Juli.",
        default_city="Pune",
        default_timezone="Asia/Kolkata",
        history_limit=10,
        schedule={"morning": "08:00", "afternoon": "13:00", "evening": "18:00", "night": "22:00"},
    )
    defaults.update(overrides)
    return BotConfig(**defaults)


class OutboxAndSchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)
        self.config = _make_config(outbox_max_attempts=2)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_outbox_idempotent_delivery_and_history_persistence(self) -> None:
        bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=777)))

        ok1 = asyncio.run(
            deliver_with_outbox(
                bot,
                self.memory,
                self.config,
                10,
                "Good morning!",
                "greeting:morning",
                "outbox:g1",
                persist_history=True,
            )
        )
        ok2 = asyncio.run(
            deliver_with_outbox(
                bot,
                self.memory,
                self.config,
                10,
                "Good morning!",
                "greeting:morning",
                "outbox:g1",
                persist_history=True,
            )
        )
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertEqual(bot.send_message.await_count, 1)
        # The greeting is persisted (dedup relies on it) but excluded from chat-history context.
        self.assertEqual(self.memory.get_history(10), [])
        persisted = self.memory.search_messages(10, query="Good morning")
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0]["message_kind"], "greeting:morning")
        self.assertEqual(self.memory.get_outbox_stats()["sent"], 1)

    def test_outbox_retries_transient_and_stops_on_permanent_error(self) -> None:
        transient_bot = SimpleNamespace(
            send_message=AsyncMock(side_effect=[TimedOut("timeout"), SimpleNamespace(message_id=88)])
        )
        ok = asyncio.run(
            deliver_with_outbox(
                transient_bot,
                self.memory,
                self.config,
                10,
                "Hello",
                "reminder",
                "outbox:t1",
                sleep_fn=AsyncMock(),
            )
        )
        self.assertTrue(ok)
        self.assertEqual(transient_bot.send_message.await_count, 2)

        perm_bot = SimpleNamespace(send_message=AsyncMock(side_effect=Forbidden("blocked")))
        ok_perm = asyncio.run(
            deliver_with_outbox(
                perm_bot,
                self.memory,
                self.config,
                10,
                "Hello",
                "reminder",
                "outbox:p1",
                sleep_fn=AsyncMock(),
            )
        )
        self.assertFalse(ok_perm)
        self.assertEqual(perm_bot.send_message.await_count, 1)
        self.assertEqual(self.memory.get_outbox_stats()["failed"], 1)

    def test_inbound_update_id_deduplication(self) -> None:
        id1 = self.memory.add_message(10, "user", "hi", update_id=500, telegram_message_id=1)
        id2 = self.memory.add_message(10, "user", "hi", update_id=500, telegram_message_id=1)
        self.assertEqual(id1, id2)
        self.assertTrue(self.memory.has_inbound_update(10, 500))
        self.assertEqual(len(self.memory.get_history(10)), 1)

    def test_greeting_grace_window(self) -> None:
        tz = ZoneInfo("Asia/Kolkata")
        self.assertTrue(_is_greeting_due_in_window(datetime(2026, 12, 28, 8, 0, tzinfo=tz), "08:00", 120))
        self.assertTrue(_is_greeting_due_in_window(datetime(2026, 12, 28, 9, 45, tzinfo=tz), "08:00", 120))
        self.assertFalse(_is_greeting_due_in_window(datetime(2026, 12, 28, 10, 5, tzinfo=tz), "08:00", 120))
        self.assertFalse(_is_greeting_due_in_window(datetime(2026, 12, 28, 7, 59, tzinfo=tz), "08:00", 120))

    def test_scheduler_job_lease_prevents_double_claim_and_recovers_after_expiry(self) -> None:
        now = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
        self.memory.ensure_scheduler_job("greeting:1:2026-12-28:morning", "greeting", now.isoformat(), chat_id=1)

        self.assertTrue(self.memory.claim_scheduler_job("greeting:1:2026-12-28:morning", "inst-a", lease_seconds=60, now_utc=now))
        self.assertFalse(self.memory.claim_scheduler_job("greeting:1:2026-12-28:morning", "inst-b", lease_seconds=60, now_utc=now))

        after_expiry = now + timedelta(seconds=61)
        self.assertTrue(
            self.memory.claim_scheduler_job("greeting:1:2026-12-28:morning", "inst-b", lease_seconds=60, now_utc=after_expiry)
        )
        self.memory.complete_scheduler_job("greeting:1:2026-12-28:morning", owner_id="inst-b")
        self.assertEqual(self.memory.get_scheduler_job_counts()["completed"], 1)

    def test_backup_and_restore_preserves_v3_tables(self) -> None:
        self.memory.add_note(1, "Keep", "important")
        self.memory.update_persona_state(1, user_name="Aarav", preferred_tone="calm")
        self.memory.set_initiative_enabled(1, True)
        backup_path = self.memory.backup_database(backup_dir=Path(self.tmpdir.name) / "backups", keep=3)

        restored = ConversationMemory(db_path=backup_path)
        self.assertEqual(restored.get_schema_version(), CURRENT_SCHEMA_VERSION)
        self.assertEqual(restored.list_notes(1)[0]["title"], "Keep")
        self.assertEqual(restored.get_persona_state(1)["user_name"], "Aarav")
        self.assertTrue(restored.get_initiative_settings(1)["enabled"])

        # Ensure backup is a valid standalone SQLite DB
        conn = sqlite3.connect(backup_path)
        try:
            self.assertEqual(conn.execute("PRAGMA integrity_check;").fetchone()[0], "ok")
        finally:
            conn.close()
