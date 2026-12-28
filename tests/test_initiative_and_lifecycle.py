from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from juli.config import BotConfig
from juli.handlers import nudge_command, persona_command, privacy_command, status_command
from juli.initiative.delivery import deliver_next_initiative
from juli.memory import ConversationMemory
from juli.persona import persona_block
from juli.stats import BotStats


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
        initiative_max_per_day=2,
        initiative_min_gap_hours=6.0,
        initiative_max_unanswered=1,
        initiative_quiet_hours_start="23:00",
        initiative_quiet_hours_end="07:00",
    )
    defaults.update(overrides)
    return BotConfig(**defaults)


class InitiativeAndLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.config = _make_config()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_initiative_requires_opt_in_and_respects_caps_quiet_hours_and_unanswered(self) -> None:
        delivered: list[str] = []

        async def fake_send(_chat: int, text: str, _kind: str, _key: str) -> bool:
            delivered.append(text)
            return True

        midday = datetime(2026, 12, 28, 6, 30, tzinfo=timezone.utc)  # 12:00 PM IST
        night = datetime(2026, 12, 28, 19, 0, tzinfo=timezone.utc)   # 12:30 AM IST

        # Default OFF -> blocked
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=midday))
        self.assertFalse(sent)
        self.assertEqual(reason, "not_opted_in")

        # Opt-in during quiet hours -> blocked
        self.memory.set_initiative_enabled(10, True)
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=night))
        self.assertFalse(sent)
        self.assertEqual(reason, "quiet_hours")

        # Opt-in during daytime -> delivered
        self.memory.add_todo(10, "Review PR")
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=midday))
        self.assertTrue(sent)
        self.assertEqual(reason, "sent")
        self.assertEqual(len(delivered), 1)

        # Unanswered limit stops second message
        later = midday + timedelta(hours=7)
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=later))
        self.assertFalse(sent)
        self.assertEqual(reason, "unanswered_limit")

        # User reply resets unanswered count; min gap still enforced
        self.memory.record_user_reply_for_initiative(10)
        too_soon = midday + timedelta(hours=2)
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=too_soon))
        self.assertFalse(sent)
        self.assertEqual(reason, "min_gap")

        # /nudge off takes effect immediately
        self.memory.set_initiative_enabled(10, False)
        sent, reason, _ = asyncio.run(deliver_next_initiative(self.memory, self.config, 10, fake_send, now_utc=later))
        self.assertFalse(sent)
        self.assertEqual(reason, "not_opted_in")

    def test_legacy_persona_db_migrates_into_main_db(self) -> None:
        legacy_path = Path(self.tmpdir.name) / "juli_persona.db"
        conn = sqlite3.connect(legacy_path)
        conn.execute("CREATE TABLE names (chat_id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE days (chat_id INTEGER, day TEXT, PRIMARY KEY (chat_id, day))")
        conn.execute("INSERT INTO names VALUES (42, 'Sthivar')")
        conn.execute("INSERT INTO days VALUES (42, '2026-12-27')")
        conn.commit()
        conn.close()

        imported = self.memory.migrate_legacy_persona_db(legacy_path)
        self.assertEqual(imported, 2)
        self.assertEqual(self.memory.get_persona_state(42)["user_name"], "Sthivar")
        self.assertEqual(self.memory.count_persona_days(42), 1)
        block = persona_block(42, memory=self.memory)
        self.assertIn("Sthivar", block)

    def test_persona_and_nudge_commands_and_export_reset_completeness(self) -> None:
        msg = SimpleNamespace(reply_text=AsyncMock())
        update = SimpleNamespace(message=msg, effective_chat=SimpleNamespace(id=55))
        ctx = SimpleNamespace(
            args=["tone", "concise"],
            bot_data={"config": self.config, "memory": self.memory, "stats": BotStats()},
            bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))),
        )
        asyncio.run(persona_command(update, ctx))
        ctx.args = ["playful", "on"]
        asyncio.run(persona_command(update, ctx))

        ctx.args = ["on"]
        asyncio.run(nudge_command(update, ctx))
        ctx.args = ["frequency", "low"]
        asyncio.run(nudge_command(update, ctx))

        # Add explicit fact and inferred interest
        self.memory.upsert_fact(55, "city", "Pune")
        self.memory.upsert_interest(55, "topic", "Python")

        export = self.memory.export_chat_data(55)
        self.assertEqual(export["persona"]["preferred_tone"], "concise")
        self.assertTrue(export["persona"]["playful_opt_in"])
        self.assertEqual(export["initiative"]["frequency"], "low")
        self.assertTrue(export["initiative"]["enabled"])
        self.assertIn("outbox_summary", export)

        # /privacy reset wipes inferred profile only
        ctx.args = ["reset"]
        asyncio.run(privacy_command(update, ctx))
        self.assertEqual(len(self.memory.list_interests(55)), 0)
        self.assertEqual(len(self.memory.list_facts(55)), 1)

        # /persona reset wipes persona state & days
        ctx.args = ["reset"]
        asyncio.run(persona_command(update, ctx))
        self.assertIsNone(self.memory.get_persona_state(55)["preferred_tone"])

        # Extended /status includes new operational metrics
        ctx.args = []
        asyncio.run(status_command(update, ctx))
        rendered = msg.reply_text.await_args.args[0]
        self.assertIn("Outbox:", rendered)
        self.assertIn("Jobs:", rendered)
        self.assertIn("Instance:", rendered)
        self.assertIn("Tool calls:", rendered)
