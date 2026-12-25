from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
from openai import RateLimitError

from juli.config import BotConfig
from juli.flows import (
    parse_agent_output,
    run_agent_flow,
    run_analysis_flow,
    run_chat_flow,
    run_greeting_flow,
)
from juli.handlers import split_message
from juli.llm import generate_reply
from juli.memory import ConversationMemory
from juli.monitor import (
    collect_fresh_alerts_for_chat,
    format_alert_message,
    should_analyze_chat,
)
from juli.time_utils import (
    compute_next_run,
    format_time_context,
    format_timezone_label,
    get_current_period,
)
from juli.tools.news_stocks import get_stock_price, search_news
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec, build_default_registry
from juli.tools.weather import describe_weather_code, fetch_weather
from juli.tools.web import fetch_webpage, is_safe_url
from juli.tools.webhooks import trigger_webhook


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


class TimeUtilsTests(unittest.TestCase):
    def test_get_current_period(self) -> None:
        self.assertEqual(get_current_period(8), "morning")
        self.assertEqual(get_current_period(14), "afternoon")
        self.assertEqual(get_current_period(19), "evening")
        self.assertEqual(get_current_period(23), "night")
        self.assertEqual(get_current_period(2), "night")

    def test_format_timezone_label_uses_ist(self) -> None:
        self.assertEqual(format_timezone_label("Asia/Kolkata"), "IST")
        self.assertEqual(format_timezone_label("Asia/Calcutta"), "IST")
        self.assertEqual(format_timezone_label("UTC"), "UTC")

    def test_time_context_mentions_ist_city_facts_traits_and_care(self) -> None:
        tz = ZoneInfo("Asia/Kolkata")
        ctx = format_time_context(
            datetime(2026, 12, 25, 23, 30, tzinfo=tz),
            "Asia/Kolkata",
            city="Mumbai",
            facts=[{"key": "name", "value": "Asha"}],
            personality_traits=[{"trait": "concise", "detail": "prefers short answers"}],
        )
        self.assertIn("IST", ctx)
        self.assertIn("Mumbai", ctx)
        self.assertIn("Asha", ctx)
        self.assertIn("concise", ctx)
        self.assertIn("dinner", ctx.lower())
        self.assertIn("sleep", ctx.lower())

    def test_compute_next_run_variants(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        base = datetime(2026, 12, 25, 10, 0, tzinfo=ist)  # Friday

        once_dt = compute_next_run("once", "2026-12-25T19:00:00", "Asia/Kolkata", after=base)
        self.assertEqual(once_dt.astimezone(ist).hour, 19)

        daily_dt = compute_next_run("daily", "09:00", "Asia/Kolkata", after=base)
        self.assertEqual(daily_dt.astimezone(ist).day, 26)

        weekday_dt = compute_next_run("weekdays", "09:00", "Asia/Kolkata", after=base)
        self.assertEqual(weekday_dt.astimezone(ist).weekday(), 0)  # Monday Dec 28

        weekly_dt = compute_next_run("weekly", "SUN 08:30", "Asia/Kolkata", after=base)
        self.assertEqual(weekly_dt.astimezone(ist).weekday(), 6)

        cron_dt = compute_next_run("cron", "0 18 * * *", "Asia/Kolkata", after=base)
        self.assertEqual(cron_dt.astimezone(ist).day, 25)
        self.assertEqual(cron_dt.astimezone(ist).hour, 18)


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_clear_history_keeps_facts_and_interests(self) -> None:
        self.memory.add_message(1, "user", "Hi")
        self.memory.upsert_fact(1, "pet", "Bruno the dog")
        self.memory.upsert_interest(1, "topic", "SpaceX", query="SpaceX launches")

        deleted = self.memory.clear_history(1)
        self.assertEqual(deleted, 1)
        self.assertEqual(self.memory.get_history(1), [])
        self.assertEqual(self.memory.list_facts(1)[0]["value"], "Bruno the dog")
        self.assertEqual(self.memory.list_interests(1)[0]["name"], "SpaceX")

    def test_notes_todos_reminders_and_pending_actions(self) -> None:
        note_id = self.memory.add_note(5, "Groceries", "Milk, bread")
        self.assertEqual(len(self.memory.list_notes(5)), 1)
        self.assertTrue(self.memory.delete_note(5, note_id))

        todo_id = self.memory.add_todo(5, "Call dentist")
        self.assertTrue(self.memory.complete_todo(5, todo_id))
        self.assertEqual(self.memory.list_todos(5, include_done=False), [])

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        rem_id = self.memory.add_reminder(5, "Stand up", "once", now_iso, now_iso, kind="plain")
        due = self.memory.get_due_reminders(now_iso)
        self.assertEqual([r["id"] for r in due], [rem_id])
        self.memory.update_reminder_run(rem_id, next_run_at=None, active=False)
        self.assertEqual(self.memory.get_due_reminders(now_iso), [])

        pending = self.memory.create_pending_action(5, "delete_note", {"note_id": 1}, "Delete note #1?")
        self.assertTrue(self.memory.resolve_pending_action(pending["token"], "confirmed"))
        self.assertFalse(self.memory.resolve_pending_action(pending["token"], "confirmed"))


class LLMClientTests(unittest.TestCase):
    def test_generate_reply_prepends_system_prompt(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  Hey!  "))]
        )

        reply = generate_reply(
            [{"role": "user", "content": "Hi"}],
            client=mock_client,
            model="test-model",
            system_prompt="Be friendly.",
        )
        self.assertEqual(reply, "Hey!")
        mock_client.chat.completions.create.assert_called_once_with(
            model="test-model",
            messages=[
                {"role": "system", "content": "Be friendly."},
                {"role": "user", "content": "Hi"},
            ],
        )

    def test_model_fallback_on_rate_limit(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {}
        err_429 = RateLimitError("rate limited", response=mock_resp, body=None)

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            err_429,
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback worked!"))]),
        ]

        reply = generate_reply(
            [{"role": "user", "content": "Hi"}],
            client=mock_client,
            models=("model-a", "model-b"),
            max_retries_per_model=1,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(reply, "Fallback worked!")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

    def test_missing_api_key_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                generate_reply([{"role": "user", "content": "Hi"}])


class AgentFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.config = _make_config()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_parse_agent_output_lenient(self) -> None:
        self.assertEqual(
            parse_agent_output('Sure! Here it is:\n```json\n{"thought": "ok", "final": "Hi! 😊"}\n```')["final"],
            "Hi! 😊",
        )
        tool = parse_agent_output('{"thought": "check", "action": "get_weather", "args": {"city": "Pune"}}')
        self.assertEqual(tool["type"], "tool")
        self.assertEqual(tool["action"], "get_weather")
        self.assertEqual(tool["args"], {"city": "Pune"})
        self.assertIsNone(parse_agent_output("plain text with no json"))

    def test_agent_executes_tool_updates_status_and_finishes(self) -> None:
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="ping",
                description="Return pong",
                parameters={},
                status_label="Pinging...",
                handler=lambda _ctx, _args: ToolResult(ok=True, output="pong-42"),
            )
        )
        statuses: list[str] = []
        responses = iter(
            [
                '{"thought": "call ping", "action": "ping", "args": {}}',
                '{"thought": "got pong", "final": "The result is pong-42! 😊"}',
            ]
        )

        outcome = run_agent_flow(
            42,
            "ping it",
            self.memory,
            self.config,
            registry=registry,
            llm_fn=lambda _msgs: next(responses),
            on_status=statuses.append,
        )
        self.assertEqual(outcome.reply, "The result is pong-42! 😊")
        self.assertEqual(outcome.used_tools, ("ping",))
        self.assertEqual(statuses, ["Pinging..."])
        self.assertEqual(len(self.memory.get_history(42)), 2)

    def test_agent_repairs_invalid_json(self) -> None:
        responses = iter(
            [
                "Oops I forgot JSON",
                '{"thought": "fixed", "final": "All good! 😊"}',
            ]
        )
        outcome = run_agent_flow(
            7,
            "hello",
            self.memory,
            self.config,
            llm_fn=lambda _msgs: next(responses),
        )
        self.assertEqual(outcome.reply, "All good! 😊")

    def test_destructive_tool_requires_confirmation_and_allowlist(self) -> None:
        note_id = self.memory.add_note(10, "Secret", "keep me")
        registry = build_default_registry(self.config)

        responses = iter([json.dumps({"thought": "del", "action": "delete_note", "args": {"note_id": note_id}})])
        outcome = run_agent_flow(
            10,
            f"delete note {note_id}",
            self.memory,
            self.config,
            registry=registry,
            llm_fn=lambda _msgs: next(responses),
        )
        self.assertIsNotNone(outcome.pending_action)
        self.assertEqual(len(self.memory.list_notes(10)), 1)  # Not deleted yet!

        # Restricted chat cannot run personal tool.
        locked_config = _make_config(allowed_chat_ids=frozenset({999}))
        ctx = ToolContext(
            chat_id=10,
            memory=self.memory,
            config=locked_config,
            timezone="Asia/Kolkata",
            city="Pune",
            now=datetime.now(timezone.utc),
            is_allowed=False,
        )
        res = registry.execute("delete_note", {"note_id": note_id}, ctx, confirmed=True)
        self.assertFalse(res.ok)

    def test_run_chat_flow_wrapper_preserves_ist_context(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_llm(messages: list[dict[str, str]]) -> str:
            captured.extend(messages)
            return '{"thought": "ok", "final": "Time for sleep! 🌙"}'

        late_night = datetime(2026, 12, 25, 23, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
        reply = run_chat_flow(42, "Still awake!", self.memory, city="Pune", now=late_night, llm_fn=fake_llm)
        self.assertIn("sleep", reply.lower())
        sys_text = " ".join(m["content"] for m in captured if m["role"] == "system")
        self.assertIn("IST", sys_text)
        self.assertIn("Pune", sys_text)


class WebWeatherNewsStocksWebhookTests(unittest.TestCase):
    def test_ssrf_guard_blocks_unsafe_urls(self) -> None:
        self.assertFalse(is_safe_url("file:///etc/passwd")[0])
        self.assertFalse(is_safe_url("http://localhost:8000/secret")[0])
        self.assertFalse(is_safe_url("http://127.0.0.1:8080/")[0])
        self.assertFalse(is_safe_url("http://169.254.169.254/latest/meta-data")[0])

    def test_fetch_webpage_strips_scripts_and_caps(self) -> None:
        mock_resp = MagicMock(status_code=200, headers={"content-type": "text/html"})
        mock_resp.text = "<html><body><script>evil()</script><p>Hello world!</p></body></html>"
        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        with patch("juli.tools.web.is_safe_url", return_value=(True, "")):
            text = fetch_webpage("https://example.com", client=mock_client, max_chars=50)
        self.assertIn("Hello world!", text)
        self.assertNotIn("evil()", text)

    def test_upgraded_weather_includes_forecast_uv_and_aqi(self) -> None:
        geo = MagicMock()
        geo.json.return_value = {"results": [{"name": "Pune", "country": "India", "latitude": 18.52, "longitude": 73.86}]}
        forecast = MagicMock()
        forecast.json.return_value = {
            "current": {
                "temperature_2m": 26.5,
                "apparent_temperature": 27.0,
                "relative_humidity_2m": 55,
                "weather_code": 2,
                "wind_speed_10m": 12.3,
            },
            "daily": {
                "time": ["2026-12-25", "2026-12-26"],
                "weather_code": [0, 61],
                "temperature_2m_max": [30, 28],
                "temperature_2m_min": [16, 17],
                "precipitation_probability_max": [10, 60],
                "uv_index_max": [6.5, 5.2],
            },
        }
        aq = MagicMock()
        aq.json.return_value = {"current": {"us_aqi": 72, "pm2_5": 22.1}}
        mock_client = MagicMock()
        mock_client.get.side_effect = [geo, forecast, aq]

        report = fetch_weather("Pune", client=mock_client)
        self.assertEqual(describe_weather_code(0), "Clear sky")
        self.assertIn("UV index: 6.5", report)
        self.assertIn("rain 60%", report)
        self.assertIn("US AQI 72 (Moderate)", report)

    def test_search_news_parses_rss(self) -> None:
        mock_resp = MagicMock()
        mock_resp.text = """<?xml version="1.0"?>
        <rss><channel><item>
          <title>ISRO launches new mission</title>
          <link>https://news.example/isro</link>
          <pubDate>Fri, 25 Dec 2026 10:00:00 GMT</pubDate>
          <source>Space Daily</source>
        </item></channel></rss>"""
        mock_client = MagicMock()
        mock_client.get.return_value = mock_resp

        items = search_news("ISRO", client=mock_client)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "ISRO launches new mission")
        self.assertEqual(items[0]["source"], "Space Daily")

    def test_get_stock_price_resolves_nse(self) -> None:
        df = pd.DataFrame({"Close": [100.0, 105.0], "High": [101.0, 106.0], "Low": [99.0, 102.0]})
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = df
        mock_ticker.fast_info = {"currency": "INR"}

        quote = get_stock_price("RELIANCE", ticker_factory=lambda _sym: mock_ticker)
        self.assertEqual(quote["symbol"], "RELIANCE.NS")
        self.assertEqual(quote["price"], 105.0)
        self.assertEqual(quote["change"], 5.0)
        self.assertEqual(quote["change_pct"], 5.0)

    def test_webhook_env_expansion_and_trigger(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(
                {
                    "actions": {
                        "post_tweet": {
                            "description": "Tweet",
                            "url": "${TEST_HOOK_URL}",
                            "headers": {"Authorization": "Bearer ${TEST_HOOK_TOKEN}"},
                        }
                    }
                },
                tmp,
            )
            tmp_path = tmp.name

        try:
            mock_resp = MagicMock(status_code=200, text="queued")
            mock_client = MagicMock()
            mock_client.request.return_value = mock_resp
            with (
                patch.dict(
                    os.environ,
                    {"TEST_HOOK_URL": "https://hooks.example.com/tweet", "TEST_HOOK_TOKEN": "tok"},
                ),
                patch("juli.tools.webhooks.is_safe_url", return_value=(True, "")),
            ):
                out = trigger_webhook("post_tweet", {"text": "Hello"}, config_path=tmp_path, client=mock_client)
            self.assertIn("HTTP 200", out)
            mock_client.request.assert_called_once_with(
                "POST",
                "https://hooks.example.com/tweet",
                json={"text": "Hello"},
                headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
            )
        finally:
            os.unlink(tmp_path)


class MonitorAndGreetingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")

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
        formatted = format_alert_message(first_batch)
        self.assertIn("Story 0", formatted)
        self.assertNotIn("*", formatted)

        second_batch = collect_fresh_alerts_for_chat(
            self.memory,
            88,
            max_alerts=3,
            news_fn=lambda _q, max_results=3: fake_hits,
            web_fn=lambda _q, max_results=2: [],
        )
        self.assertEqual([a["title"] for a in second_batch], ["Story 3", "Story 4"])

    def test_greeting_flow_fallback(self) -> None:
        result = run_greeting_flow(
            "night",
            "Mumbai",
            llm_fn=lambda _m: (_ for _ in ()).throw(RuntimeError("rate limited")),
            weather_fn=lambda c: f"Weather in {c}: Clear, 25°C.",
        )
        self.assertIn("Good night", result)
        self.assertIn("sleep", result.lower())
        self.assertIn("Weather in Mumbai", result)

    def test_split_message(self) -> None:
        self.assertEqual(split_message("hello", max_length=10), ["hello"])
        self.assertEqual(split_message("first line\nsecond line\nthird line", max_length=15), ["first line", "second line", "third line"])


if __name__ == "__main__":
    unittest.main()
