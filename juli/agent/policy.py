from __future__ import annotations

from dataclasses import dataclass

from juli.config import BotConfig


@dataclass(frozen=True)
class AuthDecision:
    allowed: bool
    reason: str = ""


def authorize_chat(config: BotConfig, chat_id: int, *, action: str = "this feature") -> AuthDecision:
    """Centralized authorization policy for messages, commands, callbacks, and background jobs."""
    if config.is_chat_allowed(chat_id):
        return AuthDecision(allowed=True)
    return AuthDecision(
        allowed=False,
        reason=f"Sorry, {action} is restricted to authorized chats only. 🔒",
    )


def ensure_production_config(config: BotConfig) -> None:
    """Fail fast if strict allowlist enforcement is required but no chats are allowlisted."""
    if config.require_chat_allowlist and not config.allowed_chat_ids:
        raise ValueError(
            "Production mode (REQUIRE_CHAT_ALLOWLIST=true / APP_ENV=production) requires "
            "ALLOWED_CHAT_IDS to contain at least one Telegram chat ID."
        )
