from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from juli.agent.output_schema import validate_agent_output
from juli.config import BotConfig
from juli.flows import run_agent_flow
from juli.memory import ConversationMemory
from juli.stats import BotStats
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec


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


class AgentReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.memory = ConversationMemory(db_path=Path(self.tmpdir.name) / "test.db")
        self.config = _make_config(max_agent_steps=2, tool_timeout_seconds=1.0)
        self.registry = ToolRegistry()
        self.registry.register(
            ToolSpec(
                name="ping",
                description="Simple ping",
                parameters={"msg": "string (required)"},
                handler=lambda _ctx, args: ToolResult(ok=True, output=f"pong:{args['msg']}"),
            )
        )
        self.registry.register(
            ToolSpec(
                name="slow_tool",
                description="Sleeps past timeout",
                parameters={},
                handler=lambda _ctx, _args: (time.sleep(2.0) or ToolResult(ok=True, output="late")),
            )
        )
        self.registry.register(
            ToolSpec(
                name="secret_tool",
                description="Restricted tool",
                parameters={"id": "int (required)"},
                restricted=True,
                handler=lambda _ctx, _args: ToolResult(ok=True, output="secret"),
            )
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_step_limit_forces_finalization_and_stops_repeated_tool_requests(self) -> None:
        calls = 0

        def stubborn_llm(_msgs: list[dict[str, str]]) -> str:
            nonlocal calls
            calls += 1
            return '{"thought": "more", "action": "ping", "args": {"msg": "loop"}}'

        stats = BotStats()
        outcome = run_agent_flow(
            1,
            "ping forever",
            self.memory,
            self.config,
            registry=self.registry,
            llm_fn=stubborn_llm,
            stats=stats,
        )
        # 2 allowed tool calls + 1 budget-hit request + 1 finalization retry = 4 total LLM calls.
        self.assertEqual(calls, 4)
        self.assertEqual(len(outcome.used_tools), 2)
        self.assertEqual(outcome.error_code, "STEP_LIMIT_FALLBACK")
        self.assertIn("step limit", outcome.reply.lower())
        self.assertEqual(stats.snapshot()["tool_successes"], 2)

    def test_step_limit_accepts_clean_final_after_forced_finalization(self) -> None:
        responses = iter(
            [
                '{"thought": "1", "action": "ping", "args": {"msg": "a"}}',
                '{"thought": "2", "action": "ping", "args": {"msg": "b"}}',
                '{"thought": "3", "action": "ping", "args": {"msg": "c"}}',
                '{"thought": "wrap", "final": "Wrapped up with a and b!"}',
            ]
        )
        outcome = run_agent_flow(
            1,
            "do pings",
            self.memory,
            self.config,
            registry=self.registry,
            llm_fn=lambda _m: next(responses),
        )
        self.assertEqual(outcome.reply, "Wrapped up with a and b!")
        self.assertEqual(len(outcome.used_tools), 2)

    def test_unknown_tool_and_invalid_args_rejected_before_execution(self) -> None:
        from datetime import datetime, timezone

        ctx = ToolContext(
            chat_id=1,
            memory=self.memory,
            config=self.config,
            timezone="Asia/Kolkata",
            city="Pune",
            now=datetime.now(timezone.utc),
            is_allowed=False,
        )
        unknown = validate_agent_output('{"action": "nope", "args": {}}', registry=self.registry, ctx=ctx)
        self.assertEqual(unknown.kind, "invalid")
        self.assertEqual(unknown.error_code, "UNKNOWN_TOOL")

        missing_arg = validate_agent_output('{"action": "ping", "args": {}}', registry=self.registry, ctx=ctx)
        self.assertEqual(missing_arg.kind, "invalid")
        self.assertEqual(missing_arg.error_code, "INVALID_ARGS")

        policy = validate_agent_output('{"action": "secret_tool", "args": {"id": 1}}', registry=self.registry, ctx=ctx)
        self.assertEqual(policy.kind, "invalid")
        self.assertEqual(policy.error_code, "POLICY_REJECTED")

        bad_type = validate_agent_output(
            '{"action": "secret_tool", "args": {"id": "abc"}}',
            registry=self.registry,
            ctx=ToolContext(
                chat_id=1,
                memory=self.memory,
                config=self.config,
                timezone="Asia/Kolkata",
                city="Pune",
                now=datetime.now(timezone.utc),
                is_allowed=True,
            ),
        )
        self.assertEqual(bad_type.kind, "invalid")
        self.assertEqual(bad_type.error_code, "INVALID_ARGS")

    def test_per_tool_timeout_returns_error_to_model(self) -> None:
        responses = iter(
            [
                '{"thought": "slow", "action": "slow_tool", "args": {}}',
                '{"thought": "done", "final": "That tool timed out, sorry!"}',
            ]
        )
        outcome = run_agent_flow(
            1,
            "run slow",
            self.memory,
            _make_config(tool_timeout_seconds=0.2),
            registry=self.registry,
            llm_fn=lambda _m: next(responses),
        )
        self.assertEqual(outcome.reply, "That tool timed out, sorry!")

    def test_llm_failure_returns_deterministic_fallback(self) -> None:
        def boom(_msgs: list[dict[str, str]]) -> str:
            raise RuntimeError("provider down")

        outcome = run_agent_flow(1, "hi", self.memory, self.config, registry=self.registry, llm_fn=boom)
        self.assertEqual(outcome.error_code, "LLM_ERROR")
        self.assertTrue(len(outcome.reply) > 10)
