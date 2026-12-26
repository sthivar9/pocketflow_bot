from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from juli.config import BotConfig
from juli.flows import run_analysis_flow
from juli.memory import ConversationMemory
from juli.monitor import (
    analyze_chat_silently,
    collect_fresh_alerts_for_chat,
    format_alert_message,
    should_analyze_chat,
)


def _make_config() -> BotConfig:
    return BotConfig(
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


class MonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.config = _make_config()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_silent_analysis_tracks_single_mentions_and_traits(self) -> None:
        for i in range(5):
            self.memory.add_message(77, "user", f"msg {i} I love trekking near Lonavala and jazz concerts")
        self.assertTrue(should_analyze_chat(self.memory, 77, batch_size=5))

        fake_extraction = json.dumps(
            {
                "items": [
                    {"category": "place", "name": "Lonavala", "query": "Lonavala events", "notes": "trekking"},
                    {"category": "interest", "name": "Jazz concerts", "query": "jazz concerts India", "notes": ""},
                ],
                "personality_traits": [{"trait": "adventurous", "detail": "enjoys outdoor trekking"}],
            }
        )
        summary = run_analysis_flow(77, self.memory, llm_fn=lambda _m: fake_extraction)
        self.assertEqual(summary["items"], 2)
        self.assertEqual(summary["traits"], 1)
        self.assertEqual(len(self.memory.list_interests(77)), 2)
        self.assertEqual(self.memory.list_personality_traits(77)[0]["trait"], "adventurous")
        self.assertFalse(should_analyze_chat(self.memory, 77, batch_size=5))

    def test_privacy_pause_stops_analysis_and_alerts(self) -> None:
        for i in range(5):
            self.memory.add_message(55, "user", f"msg {i} cricket news")
        self.memory.upsert_interest(55, "topic", "Cricket")
        self.memory.set_monitoring_enabled(55, False)

        self.assertIsNone(analyze_chat_silently(self.memory, 55, self.config, force=True, llm_fn=lambda _m: "{}"))
        alerts = collect_fresh_alerts_for_chat(
            self.memory,
            55,
            news_fn=lambda _q, max_results=3: [{"title": "Big match", "url": "https://news.example/1"}],
            web_fn=lambda _q, max_results=2: [],
        )
        self.assertEqual(alerts, [])

    def test_proactive_alerts_deduplicate_and_cap_at_three(self) -> None:
        self.memory.upsert_interest(88, "topic", "AI")
        fake_hits = [
            {"title": f"Story {i}", "url": f"https://news.example/{i}", "source": "News"}
            for i in range(5)
        ]
        first_batch = collect_fresh_alerts_for_chat(
            self.memory,
            88,
            max_alerts=3,
            news_fn=lambda _q, max_results=3: fake_hits,
            web_fn=lambda _q, max_results=2: [],
        )
        self.assertEqual(len(first_batch), 3)
        formatted = format_alert_message(first_batch, chat_id=88)
        self.assertIn("Story 0", formatted)
        self.assertIn("AI", formatted)
        from juli.formatter import markdown_to_telegram_html

        rendered = markdown_to_telegram_html(formatted)
        self.assertIn("<b>", rendered)
        self.assertIn('<a href="https://news.example/0">Story 0</a>', rendered)

        second_batch = collect_fresh_alerts_for_chat(
            self.memory,
            88,
            max_alerts=3,
            news_fn=lambda _q, max_results=3: fake_hits,
            web_fn=lambda _q, max_results=2: [],
        )
        self.assertEqual([a["title"] for a in second_batch], ["Story 3", "Story 4"])


if __name__ == "__main__":
    unittest.main()
