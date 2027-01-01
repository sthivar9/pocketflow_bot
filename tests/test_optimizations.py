from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from juli.cache import TTLCache
from juli.coerce import parse_bool
from juli.config import BotConfig
from juli.memory import ConversationMemory
from juli.monitor import collect_fresh_alerts_for_chat


def _make_config() -> BotConfig:
    return BotConfig(
        bot_token="test-bot-token",
        ai_api_key="test-ai-key",
        ai_base_url="https://openrouter.ai/api/v1",
        ai_model="openrouter/free",
        ai_models=("openrouter/free",),
        system_prompt="You are Juli.",
        default_city="Pune",
        default_timezone="Asia/Kolkata",
        history_limit=20,
        schedule={"morning": "08:00", "afternoon": "13:00", "evening": "18:00", "night": "22:00"},
    )


class ParseBoolTests(unittest.TestCase):
    def test_python_truthiness_trap_is_fixed(self) -> None:
        # bool("false") is True in Python; the helper must read the words.
        self.assertFalse(parse_bool("false"))
        self.assertFalse(parse_bool("False"))
        self.assertFalse(parse_bool("0"))
        self.assertFalse(parse_bool("no"))
        self.assertTrue(parse_bool("true"))
        self.assertTrue(parse_bool(True))
        self.assertFalse(parse_bool(False))
        self.assertFalse(parse_bool(None))
        self.assertTrue(parse_bool(None, default=True))
        self.assertTrue(parse_bool(1))
        self.assertFalse(parse_bool(0))
        self.assertFalse(parse_bool("garbage"))
        self.assertTrue(parse_bool("garbage", default=True))


class TTLCacheTests(unittest.TestCase):
    def test_hits_after_set_and_expires(self) -> None:
        cache = TTLCache(maxsize=4, default_ttl_seconds=60.0)
        cache.set("k", {"v": 1})
        self.assertEqual(cache.get("k"), {"v": 1})
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 0)

        # Expire immediately by setting a zero TTL.
        cache.set("gone", "x", ttl_seconds=0.0)
        self.assertIsNone(cache.get("gone"))

    def test_bounded_eviction(self) -> None:
        cache = TTLCache(maxsize=2, default_ttl_seconds=60.0)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertLessEqual(len(cache._store), 2)

    def test_get_or_set_calls_producer_once(self) -> None:
        cache = TTLCache(default_ttl_seconds=60.0)
        calls = {"n": 0}

        def producer():
            calls["n"] += 1
            return calls["n"]

        self.assertEqual(cache.get_or_set("x", producer), 1)
        self.assertEqual(cache.get_or_set("x", producer), 1)
        self.assertEqual(calls["n"], 1)


class WeatherCacheTests(unittest.TestCase):
    def test_second_fetch_uses_cache(self) -> None:
        from juli.tools.weather import fetch_weather

        fresh_cache = TTLCache(default_ttl_seconds=60.0)
        geo_resp = MagicMock()
        geo_resp.json.return_value = {"results": [{"name": "Pune", "country": "India", "latitude": 18.5, "longitude": 73.8}]}
        forecast_resp = MagicMock()
        forecast_resp.json.return_value = {
            "current": {
                "temperature_2m": 30,
                "apparent_temperature": 31,
                "relative_humidity_2m": 40,
                "wind_speed_10m": 8,
                "weather_code": 0,
            },
            "daily": {"time": ["2026-12-31"], "temperature_2m_max": [33], "temperature_2m_min": [22],
                      "precipitation_probability_max": [0], "uv_index_max": [7], "weather_code": [0]},
        }
        aq_resp = MagicMock()
        aq_resp.json.return_value = {"current": {"us_aqi": 55, "pm2_5": 12}}

        client = MagicMock()
        client.get.side_effect = [geo_resp, forecast_resp, aq_resp]

        with patch("juli.tools.weather.get_cache", return_value=fresh_cache), \
             patch("juli.tools.weather.get_http_client", return_value=client), \
             patch.dict("os.environ", {"WEATHER_CACHE_TTL_MINUTES": "30"}):
            first = fetch_weather("Pune")
            second = fetch_weather("pune")  # case-insensitive key

        self.assertEqual(first, second)
        # 3 HTTP calls for the first fetch (geo + forecast + air quality); the cached one costs none.
        self.assertEqual(client.get.call_count, 3)


class NewsCacheTests(unittest.TestCase):
    def test_identical_news_query_cached(self) -> None:
        from juli.tools.news_stocks import search_news

        rss = (
            '<?xml version="1.0"?><rss><channel>'
            "<item><title>Headline</title><link>https://x.test/1</link>"
            "<pubDate>Mon</pubDate><source>Src</source></item>"
            "</channel></rss>"
        )
        resp = MagicMock()
        resp.text = rss
        client = MagicMock()
        client.get.return_value = resp

        cache = TTLCache(default_ttl_seconds=600.0)
        with patch("juli.tools.news_stocks.get_cache", return_value=cache), \
             patch.dict("os.environ", {"SEARCH_CACHE_TTL_MINUTES": "10"}):
            first = search_news("cricket", client=client)
            second = search_news("cricket", client=client)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)


class SharedHttpPoolTests(unittest.TestCase):
    def test_same_thread_returns_same_client(self) -> None:
        from juli.tools.http_pool import get_http_client

        a = get_http_client(timeout=5.0)
        b = get_http_client(timeout=5.0)
        self.assertIs(a, b)
        self.assertFalse(a.is_closed)


class MonitorParallelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.now = datetime(2026, 12, 30, 10, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _fresh_ts(self, hours_ago: float = 2.0) -> str:
        return (self.now - timedelta(hours=hours_ago)).isoformat()

    def test_parallel_fetch_preserves_order_and_caps(self) -> None:
        # New monitor contract: interests need >=2 mentions and fresh pub_dates.
        for name in ("alpha", "beta", "gamma"):
            for _ in range(2):
                self.memory.upsert_interest(42, "topic", name, mentioned_at=self._fresh_ts(1))

        def fake_news(query, max_results=5):
            return [
                {
                    "title": f"Fresh about {query}",
                    "url": f"https://n.test/{query}",
                    "pub_date": self._fresh_ts(1),
                }
            ]

        alerts = collect_fresh_alerts_for_chat(
            self.memory,
            42,
            max_alerts=2,
            now_utc=self.now,
            news_fn=fake_news,
            web_fn=lambda _q, max_results=3: [],
        )
        self.assertEqual(len(alerts), 2)
        # Parallel fetch must not scramble the deterministic interest order.
        self.assertEqual(alerts[0]["interest"], "alpha")
        self.assertEqual(alerts[1]["interest"], "beta")

        # collect_fresh_alerts_for_chat no longer marks seen (callers do after delivery),
        # so a repeat call re-selects the same items until the caller persists them.
        again = collect_fresh_alerts_for_chat(
            self.memory,
            42,
            max_alerts=2,
            now_utc=self.now,
            news_fn=fake_news,
            web_fn=lambda _q, max_results=3: [],
        )
        self.assertEqual([a["interest"] for a in again], ["alpha", "beta"])


class ConfigCliTests(unittest.TestCase):
    def test_format_config_redacts_secrets(self) -> None:
        from juli.cli import format_config

        cfg = replace(
            _make_config(),
            bot_token="123456:AAbbccddEEffggHHiiJJkkLLmmNNopqrs",
            ai_api_key="sk-secret-value",
            ai_background_model="cheap-model",
        )
        rendered = format_config(cfg)

        self.assertIn("cheap-model", rendered)
        self.assertNotIn("123456:AAbbccddEEffggHHiiJJkkLLmmNNopqrs", rendered)

    def test_chat_id_alias(self) -> None:
        from juli.config import _parse_chat_id_allowlist

        with patch.dict("os.environ", {"CHAT_ID": "777", "ALLOWED_CHAT_IDS": ""}, clear=False):
            self.assertEqual(_parse_chat_id_allowlist(), frozenset({777}))

        with patch.dict("os.environ", {"CHAT_ID": "777", "ALLOWED_CHAT_IDS": "888,999"}, clear=False):
            self.assertEqual(_parse_chat_id_allowlist(), frozenset({888, 999}))


class LlmSemaphoreTests(unittest.TestCase):
    def test_background_budget_is_separate(self) -> None:
        import juli.llm as llm

        llm.configure_concurrency(interactive=1, background=1)
        # Background calls must not be blocked by a held interactive slot.
        llm._INTERACTIVE_SEMAPHORE.acquire()
        try:
            self.assertTrue(llm._BACKGROUND_SEMAPHORE.acquire(timeout=1.0))
            llm._BACKGROUND_SEMAPHORE.release()
        finally:
            llm._INTERACTIVE_SEMAPHORE.release()

        # Restore defaults for other tests.
        llm.configure_concurrency(2, 1)

    def test_usage_tokens_recorded(self) -> None:
        from juli.llm import generate_reply
        from juli.stats import BotStats

        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = "hello"
        response.usage.prompt_tokens = 120
        response.usage.completion_tokens = 45

        client = MagicMock()
        client.chat.completions.create.return_value = response

        stats = BotStats()
        out = generate_reply([{"role": "user", "content": "hi"}], client=client, stats=stats)
        self.assertEqual(out, "hello")
        snap = stats.snapshot()
        self.assertEqual(snap["llm_prompt_tokens"], 120)
        self.assertEqual(snap["llm_completion_tokens"], 45)


if __name__ == "__main__":
    unittest.main()
