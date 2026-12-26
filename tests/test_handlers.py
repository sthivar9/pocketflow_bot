from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from juli.config import BotConfig
from juli.handlers import handle_confirmation_callback, split_message, status_command
from juli.memory import ConversationMemory
from juli.stats import BotStats
from juli.tools.registry import build_default_registry


def _make_config(**overrides) -> BotConfig:
    defaults = dict(
        bot_token="test-bot-token",
        ai_api_key="test-ai-key",
        ai_base_url="https://openrouter.ai/api/v1",
        ai_model="openrouter/free",
        ai_models=("openrouter/free",),
        system_prompt="You are Juli, a friendly assistant.",
        default_city="Pune",
        default_timezone="Asia/Kolkata",
        history_limit=20,
        schedule={"morning": "08:00", "afternoon": "13:00", "evening": "18:00", "night": "22:00"},
    )
    defaults.update(overrides)
    return BotConfig(**defaults)


class HandlersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.config = _make_config()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_split_message(self) -> None:
        self.assertEqual(split_message("hello", max_length=10), ["hello"])
        self.assertEqual(
            split_message("first line\nsecond line\nthird line", max_length=15),
            ["first line", "second line", "third line"],
        )

    def test_status_command_reports_health(self) -> None:
        stats = BotStats()
        stats.record_message()
        stats.record_llm_call(fallback_used=True)

        msg = SimpleNamespace(reply_text=AsyncMock())
        update = SimpleNamespace(message=msg, effective_chat=SimpleNamespace(id=1))
        context = SimpleNamespace(
            bot_data={"config": self.config, "memory": self.memory, "stats": stats}
        )

        asyncio.run(status_command(update, context))
        sent_text = msg.reply_text.await_args.args[0]
        self.assertIn("Juli System Status", sent_text)
        self.assertIn("mode=<code>wal</code>", sent_text)
        self.assertIn("fallbacks=<code>1</code>", sent_text)

    def test_confirmation_callback_expiry_and_replay_protection(self) -> None:
        registry = build_default_registry(self.config)
        expired = self.memory.create_pending_action(10, "delete_note", {"note_id": 1}, "Delete note #1?", ttl_seconds=60)
        # Force expiry timestamp into the past.
        past = (datetime.now(timezone.utc) - timedelta(minutes=5)).replace(microsecond=0).isoformat()
        with self.memory._write_conn() as conn:
            conn.execute("UPDATE pending_actions SET expires_at = ? WHERE token = ?", (past, expired["token"]))

        query_msg = SimpleNamespace(chat_id=10, edit_text=AsyncMock())
        query = SimpleNamespace(
            data=f"confirm:{expired['token']}",
            message=query_msg,
            answer=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)
        context = SimpleNamespace(
            bot_data={
                "memory": self.memory,
                "config": self.config,
                "registry": registry,
                "llm_fn": lambda _m: "ok",
            }
        )
        asyncio.run(handle_confirmation_callback(update, context))
        self.assertIn("expired", query_msg.edit_text.await_args.args[0].lower())
        self.assertEqual(self.memory.get_pending_action(expired["token"])["status"], "expired")

        # Replay after expiry is refused cleanly.
        asyncio.run(handle_confirmation_callback(update, context))
        self.assertIn("already handled", query_msg.edit_text.await_args.args[0].lower())


if __name__ == "__main__":
    unittest.main()
