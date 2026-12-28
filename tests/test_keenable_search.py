from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from juli.config import BotConfig
from juli.handlers import status_command
from juli.memory import ConversationMemory
from juli.stats import BotStats
from juli.tools.registry import ToolContext, ToolRegistry
from juli.tools.web import keenable_search, register_web_tools, web_search


def _make_config(**overrides) -> BotConfig:
    defaults = dict(
        bot_token="test-bot-token",
        ai_api_key="test-ai-key",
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


class KeenableSearchTests(unittest.TestCase):
    def test_keyless_search_calls_public_endpoint_with_title_header(self) -> None:
        resp = httpx.Response(
            200,
            json={
                "query": "python 3.13 release",
                "mode": "pro",
                "results": [
                    {
                        "title": "Python 3.13 Release Notes",
                        "url": "https://docs.python.org/3/whatsnew/3.13.html",
                        "snippet": "Summary of changes",
                        "published_at": "2026-10-07T00:00:00Z",
                    }
                ],
            },
            request=httpx.Request("POST", "https://api.keenable.ai/v1/search/public"),
        )
        client = MagicMock()
        client.post.return_value = resp

        hits = keenable_search(
            "python 3.13 release",
            max_results=3,
            site="python.org",
            published_after="30d",
            client=client,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["title"], "Python 3.13 Release Notes")
        self.assertEqual(hits[0]["published_at"], "2026-10-07T00:00:00Z")

        url, kwargs = client.post.call_args.args[0], client.post.call_args.kwargs
        self.assertEqual(url, "https://api.keenable.ai/v1/search/public")
        self.assertEqual(kwargs["headers"]["X-Keenable-Title"], "JuliBot")
        self.assertNotIn("X-API-Key", kwargs["headers"])
        self.assertEqual(kwargs["json"]["site"], "python.org")
        self.assertEqual(kwargs["json"]["published_after"], "30d")
        self.assertEqual(kwargs["json"]["max_results"], 3)
        self.assertNotIn("mode", kwargs["json"])

    def test_keyed_search_uses_api_key_and_mode(self) -> None:
        resp = httpx.Response(
            200,
            json={"query": "ai news", "mode": "realtime", "results": []},
            request=httpx.Request("POST", "https://api.keenable.ai/v1/search"),
        )
        client = MagicMock()
        client.post.return_value = resp

        keenable_search(
            "ai news",
            api_key="keen_secret_key_123456",
            mode="realtime",
            snippet_max_length=50,
            client=client,
        )
        url, kwargs = client.post.call_args.args[0], client.post.call_args.kwargs
        self.assertEqual(url, "https://api.keenable.ai/v1/search")
        self.assertEqual(kwargs["headers"]["X-API-Key"], "keen_secret_key_123456")
        self.assertEqual(kwargs["json"]["mode"], "realtime")
        self.assertEqual(kwargs["json"]["snippet_max_length"], 180)

    def test_auto_mode_falls_back_to_ddgs_and_redacts_key(self) -> None:
        fake_ddgs_hits = [{"title": "DDG hit", "url": "https://ddg.example", "snippet": "fallback worked"}]
        with (
            patch(
                "juli.tools.web.keenable_search",
                side_effect=RuntimeError("boom keen_secret_987654"),
            ),
            patch("juli.tools.web.ddgs_search", return_value=fake_ddgs_hits) as mock_ddgs,
        ):
            hits = web_search(
                "test query",
                provider="auto",
                keenable_api_key="keen_secret_987654",
                site="example.com",
            )
        self.assertEqual(hits, fake_ddgs_hits)
        mock_ddgs.assert_called_once()

    def test_keenable_only_mode_raises_without_fallback(self) -> None:
        with (
            patch("juli.tools.web.keenable_search", side_effect=RuntimeError("rate limited")),
            patch("juli.tools.web.ddgs_search") as mock_ddgs,
        ):
            with self.assertRaises(RuntimeError):
                web_search("test", provider="keenable")
        mock_ddgs.assert_not_called()

    def test_ddgs_only_mode_skips_keenable(self) -> None:
        with (
            patch("juli.tools.web.keenable_search") as mock_keen,
            patch("juli.tools.web.ddgs_search", return_value=[]) as mock_ddgs,
        ):
            web_search("test", provider="ddgs", site="example.com")
        mock_keen.assert_not_called()
        mock_ddgs.assert_called_once()

    def test_error_message_redacts_api_key(self) -> None:
        client = MagicMock()
        client.post.side_effect = RuntimeError("Failed with key keen_super_secret_abc")
        with self.assertRaises(RuntimeError) as ctx:
            keenable_search("hello", api_key="keen_super_secret_abc", client=client)
        self.assertNotIn("keen_super_secret_abc", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_tool_handler_formats_published_date_and_wraps_untrusted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            memory = ConversationMemory(db_path=Path(tmpdir) / "test.db")
            cfg = _make_config(keenable_api_key="keen_123456", web_search_provider="auto")
            registry = ToolRegistry()
            register_web_tools(registry)
            ctx = ToolContext(
                chat_id=1,
                memory=memory,
                config=cfg,
                timezone="Asia/Kolkata",
                city="Pune",
                now=datetime.now(timezone.utc),
            )
            fake_hits = [
                {
                    "title": "Example Result",
                    "url": "https://example.com/post",
                    "snippet": "Clean markdown snippet",
                    "published_at": "2026-12-20T12:00:00Z",
                }
            ]
            with patch("juli.tools.web.web_search", return_value=fake_hits) as mock_ws:
                res = registry.execute(
                    "web_search",
                    {"query": "example", "site": "example.com", "published_after": "7d"},
                    ctx,
                )
            self.assertTrue(res.ok)
            self.assertIn("Example Result (2026-12-20)", res.output)
            self.assertIn("<untrusted_external_content", res.output)
            self.assertEqual(mock_ws.call_args.kwargs["keenable_api_key"], "keen_123456")
            self.assertEqual(mock_ws.call_args.kwargs["site"], "example.com")
            self.assertEqual(mock_ws.call_args.kwargs["published_after"], "7d")

    def test_config_and_status_reflect_keenable(self) -> None:
        env = {
            "BOT_TOKEN": "123456:ABCDEF",
            "AI_API_KEY": "sk-test",
            "KEENABLE_API_KEY": "keen_abc123",
            "KEENABLE_MODE": "realtime",
            "KEENABLE_SNIPPET_MAX_LENGTH": "99999",
            "WEB_SEARCH_PROVIDER": "auto",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = BotConfig.from_env()
        self.assertEqual(cfg.keenable_api_key, "keen_abc123")
        self.assertEqual(cfg.keenable_mode, "realtime")
        self.assertEqual(cfg.keenable_snippet_max_length, 10000)

        with tempfile.TemporaryDirectory() as tmpdir:
            memory = ConversationMemory(db_path=Path(tmpdir) / "test.db")
            msg = SimpleNamespace(reply_text=AsyncMock())
            update = SimpleNamespace(message=msg, effective_chat=SimpleNamespace(id=1))
            ctx = SimpleNamespace(bot_data={"config": cfg, "memory": memory, "stats": BotStats()})
            asyncio.run(status_command(update, ctx))
            rendered = msg.reply_text.await_args.args[0]
            self.assertIn("Search:", rendered)
            self.assertIn("keenable keyed", rendered)
            self.assertNotIn("keen_abc123", rendered)
