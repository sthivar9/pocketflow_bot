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

