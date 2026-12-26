from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from juli.config import BotConfig
from juli.memory import ConversationMemory

logger = logging.getLogger(__name__)


@dataclass
class ToolContext:
    chat_id: int
    memory: ConversationMemory
    config: BotConfig
    timezone: str
    city: str
    now: datetime
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None
    depth: int = 0
    is_allowed: bool = True


@dataclass
class ToolResult:
    ok: bool
    output: str
    requires_confirmation: bool = False
    confirmation_summary: str = ""
    untrusted_source: str = ""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]
    handler: Callable[[ToolContext, dict], ToolResult]
    status_label: str = "Working..."
    requires_confirmation: bool = False
    restricted: bool = False
    allow_in_background: bool = True
    untrusted_output: bool = False
    summary_fn: Callable[[ToolContext, dict], str] | None = None


class ToolRegistry:
    """Central registry for all tools available to Juli's agent loop."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def available_tools(self, ctx: ToolContext) -> list[ToolSpec]:
        items: list[ToolSpec] = []
        for spec in self._tools.values():
            if spec.restricted and not ctx.is_allowed:
                continue
            if ctx.depth > 0 and not spec.allow_in_background:
                continue
            items.append(spec)
        return items

    def render_tool_docs(self, ctx: ToolContext) -> str:
        lines: list[str] = []
        for spec in self.available_tools(ctx):
            params = ", ".join(f"{k}: {v}" for k, v in spec.parameters.items()) or "none"
            flags = []
            if spec.requires_confirmation:
                flags.append("asks user confirmation")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"- {spec.name}({params}): {spec.description}{flag_str}")
        return "\n".join(lines)

    def execute(
        self,
        name: str,
        args: dict,
        ctx: ToolContext,
        *,
        confirmed: bool = False,
    ) -> ToolResult:
        spec = self.get(name)
        if not spec:
            return ToolResult(ok=False, output=f"Unknown tool: {name!r}.")

        if spec.restricted and not ctx.is_allowed:
            return ToolResult(
                ok=False,
                output="This tool is restricted to allowlisted chats only.",
            )

        if ctx.depth > 0 and not spec.allow_in_background and not confirmed:
            return ToolResult(
                ok=False,
                output=f"Tool {name!r} cannot run automatically in background tasks.",
            )

        safe_args = args if isinstance(args, dict) else {}
        if spec.requires_confirmation and not confirmed:
            summary = (
                spec.summary_fn(ctx, safe_args)
                if spec.summary_fn
                else f"Run {spec.name} with {safe_args}"
            )
            return ToolResult(
                ok=True,
                output=summary,
                requires_confirmation=True,
                confirmation_summary=summary,
            )

        try:
            return spec.handler(ctx, safe_args)
        except Exception as exc:
            logger.exception("Tool %s failed for chat_id=%s", name, ctx.chat_id)
            return ToolResult(ok=False, output=f"Tool {name} failed: {exc}")


def build_default_registry(config: BotConfig | None = None) -> ToolRegistry:
    from juli.tools.daily_briefs import register_daily_brief_tools
    from juli.tools.github_tool import register_github_tools
    from juli.tools.interests import register_interest_tools
    from juli.tools.news_stocks import register_news_stock_tools
    from juli.tools.personal import register_personal_tools
    from juli.tools.reminders import register_reminder_tools
    from juli.tools.weather import register_weather_tools
    from juli.tools.web import register_web_tools
    from juli.tools.webhooks import register_webhook_tools

    registry = ToolRegistry()
    register_web_tools(registry)
    register_weather_tools(registry)
    register_news_stock_tools(registry)
    register_daily_brief_tools(registry)
    register_github_tools(registry)
    register_personal_tools(registry)
    register_reminder_tools(registry)
    register_interest_tools(registry)
    register_webhook_tools(registry, config=config)
    return registry
