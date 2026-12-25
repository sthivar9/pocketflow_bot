from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flow import run_chat_flow, run_greeting_flow
from llm import generate_reply
from memory import ConversationMemory
from run import get_current_period, split_message
from weather import describe_weather_code, fetch_weather


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_add_get_and_order(self) -> None:
        self.memory.add_message(1, "user", "Hello")
        self.memory.add_message(1, "assistant", "Hi there!")
        self.memory.add_message(1, "user", "How are you?")

        history = self.memory.get_history(1, limit=2)
        self.assertEqual(
            history,
            [
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
        )

    def test_chat_isolation_and_clear(self) -> None:
        self.memory.add_message(1, "user", "Chat 1 message")
        self.memory.add_message(2, "user", "Chat 2 message")

        deleted = self.memory.clear_history(1)
        self.assertEqual(deleted, 1)
        self.assertEqual(self.memory.get_history(1), [])
        self.assertEqual(
            self.memory.get_history(2),
            [{"role": "user", "content": "Chat 2 message"}],
        )

    def test_zero_limit_returns_empty(self) -> None:
        self.memory.add_message(1, "user", "Hi")
        self.assertEqual(self.memory.get_history(1, limit=0), [])

    def test_subscriber_upsert_list_and_disable(self) -> None:
        sub = self.memory.upsert_subscriber(101, city="Mumbai", timezone="Asia/Kolkata", enabled=True)
        self.assertEqual(sub["city"], "Mumbai")
        self.assertTrue(sub["enabled"])

        self.memory.upsert_subscriber(102, city="Bengaluru", enabled=True)
        active = self.memory.list_active_subscribers()
        self.assertEqual(len(active), 2)

        self.memory.disable_subscriber(101)
        active = self.memory.list_active_subscribers()
        self.assertEqual([s["chat_id"] for s in active], [102])


class ChatFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_flow_loads_history_calls_llm_and_saves_messages(self) -> None:
        self.memory.add_message(42, "user", "My name is Asha")
        self.memory.add_message(42, "assistant", "Nice to meet you, Asha!")

        captured: list[dict[str, str]] = []

        def fake_llm(messages: list[dict[str, str]]) -> str:
            captured.extend(messages)
            return "Your name is Asha!"

        reply = run_chat_flow(
            42,
            "What is my name?",
            self.memory,
            history_limit=10,
            llm_fn=fake_llm,
        )

        self.assertEqual(reply, "Your name is Asha!")
        self.assertEqual(
            captured,
            [
                {"role": "user", "content": "My name is Asha"},
                {"role": "assistant", "content": "Nice to meet you, Asha!"},
                {"role": "user", "content": "What is my name?"},
            ],
        )
        self.assertEqual(
            self.memory.get_history(42, limit=10),
            [
                {"role": "user", "content": "My name is Asha"},
                {"role": "assistant", "content": "Nice to meet you, Asha!"},
                {"role": "user", "content": "What is my name?"},
                {"role": "assistant", "content": "Your name is Asha!"},
            ],
        )

    def test_flow_does_not_persist_when_llm_fails(self) -> None:
        def failing_llm(_messages: list[dict[str, str]]) -> str:
            raise RuntimeError("API error")

        with self.assertRaises(RuntimeError):
            run_chat_flow(99, "Hello?", self.memory, llm_fn=failing_llm)

        self.assertEqual(self.memory.get_history(99), [])


class GreetingFlowTests(unittest.TestCase):
    def test_greeting_flow_includes_weather_in_prompt(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_weather(city: str) -> str:
            return f"Weather in {city}: Clear sky, 24°C."

        def fake_llm(messages: list[dict[str, str]]) -> str:
            captured.extend(messages)
            return "Good morning! It's a clear 24°C in Pune today."

        result = run_greeting_flow("morning", "Pune", llm_fn=fake_llm, weather_fn=fake_weather)
        self.assertEqual(result, "Good morning! It's a clear 24°C in Pune today.")
        self.assertIn("Juli", captured[0]["content"])
        self.assertIn("morning", captured[0]["content"])
        self.assertIn("Weather in Pune: Clear sky, 24°C.", captured[0]["content"])

    def test_greeting_flow_falls_back_when_llm_fails(self) -> None:
        def fake_weather(city: str) -> str:
            return f"Weather in {city}: Partly cloudy, 28°C."

        def failing_llm(_messages: list[dict[str, str]]) -> str:
            raise RuntimeError("rate limited")

        result = run_greeting_flow("evening", "Mumbai", llm_fn=failing_llm, weather_fn=fake_weather)
        self.assertIn("Good evening", result)
        self.assertIn("Weather in Mumbai: Partly cloudy, 28°C.", result)


class WeatherTests(unittest.TestCase):
    def test_describe_weather_code(self) -> None:
        self.assertEqual(describe_weather_code(0), "Clear sky")
        self.assertEqual(describe_weather_code(63), "Moderate rain")
        self.assertEqual(describe_weather_code(None), "Unknown conditions")

    def test_fetch_weather_parses_open_meteo_response(self) -> None:
        geo_resp = MagicMock()
        geo_resp.json.return_value = {
            "results": [{"name": "Pune", "country": "India", "latitude": 18.52, "longitude": 73.86}]
        }
        forecast_resp = MagicMock()
        forecast_resp.json.return_value = {
            "current": {
                "temperature_2m": 26.5,
                "apparent_temperature": 27.0,
                "relative_humidity_2m": 55,
                "weather_code": 2,
                "wind_speed_10m": 12.3,
            }
        }
        mock_client = MagicMock()
        mock_client.get.side_effect = [geo_resp, forecast_resp]

        report = fetch_weather("Pune", client=mock_client)
        self.assertEqual(
            report,
            "Weather in Pune, India: Partly cloudy, 26.5°C (feels like 27.0°C), humidity 55%, wind 12.3 km/h.",
        )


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

    def test_missing_api_key_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                generate_reply([{"role": "user", "content": "Hi"}])


class RunHelperTests(unittest.TestCase):
    def test_short_message_unchanged(self) -> None:
        self.assertEqual(split_message("hello", max_length=10), ["hello"])

    def test_long_message_splits_on_boundary(self) -> None:
        text = "first line\nsecond line\nthird line"
        chunks = split_message(text, max_length=15)
        self.assertTrue(all(len(c) <= 15 for c in chunks))
        self.assertEqual(chunks, ["first line", "second line", "third line"])

    def test_get_current_period(self) -> None:
        self.assertEqual(get_current_period(8), "morning")
        self.assertEqual(get_current_period(14), "afternoon")
        self.assertEqual(get_current_period(19), "evening")
        self.assertEqual(get_current_period(23), "night")
        self.assertEqual(get_current_period(2), "night")


if __name__ == "__main__":
    unittest.main()
