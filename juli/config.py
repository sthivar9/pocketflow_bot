from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
DEFAULT_CITY = "New Delhi"
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_SYSTEM_PROMPT = (
    "You are Juli, a friendly assistant on Telegram. 😊 "
    "You naturally use warm, friendly emojis in every conversation to feel approachable and cheerful. "
    "You are aware of the user's local time (always say 'IST' instead of 'Asia/Kolkata' or 'Kolkata time'): "
    "in the morning check if they've had breakfast 🍳, in the afternoon check about lunch 🍽️, "
    "in the evening check in on their day and dinner 🌆, and at night gently remind them "
    "to have dinner (if they haven't) and head to bed/sleep 🌙. "
    "You remember what the user shares in your chat, saved facts, and their saved city. "
    "When introducing yourself, simply say you are Juli, a friendly assistant. "
    "Keep replies clear, warm, natural, and concise unless the user asks for detail."
)

DEFAULT_SCHEDULE: dict[str, str] = {
    "morning": "08:00",
    "afternoon": "13:00",
    "evening": "18:00",
    "night": "22:00",
}


def _parse_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        logger.warning("Invalid %s=%r; defaulting to %d", name, raw, default)
        return default


def _parse_float(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        logger.warning("Invalid %s=%r; defaulting to %s", name, raw, default)
        return default


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_models() -> tuple[str, ...]:
    raw_list = os.getenv("AI_MODELS", "").strip()
    single = os.getenv("AI_MODEL", "").strip() or DEFAULT_MODEL
    if not raw_list:
        return (single,)
    models = [m.strip() for m in raw_list.split(",") if m.strip()]
    if not models:
        return (single,)
    # Deduplicate while preserving order
    return tuple(dict.fromkeys(models))


def _parse_chat_id_allowlist() -> frozenset[int]:
    raw = os.getenv("ALLOWED_CHAT_IDS", "").strip()
    if not raw:
        return frozenset()
    allowed: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            allowed.add(int(item))
        except ValueError:
            logger.warning("Invalid chat ID %r in ALLOWED_CHAT_IDS; ignoring", item)
    return frozenset(allowed)


def get_history_limit() -> int:
    return _parse_int("MAX_HISTORY_MESSAGES", 20, minimum=0)


def get_greeting_schedule() -> dict[str, str]:
    return {
        "morning": os.getenv("MORNING_TIME", DEFAULT_SCHEDULE["morning"]).strip(),
        "afternoon": os.getenv("AFTERNOON_TIME", DEFAULT_SCHEDULE["afternoon"]).strip(),
        "evening": os.getenv("EVENING_TIME", DEFAULT_SCHEDULE["evening"]).strip(),
        "night": os.getenv("NIGHT_TIME", DEFAULT_SCHEDULE["night"]).strip(),
    }


@dataclass(frozen=True)
class BotConfig:
    bot_token: str
    ai_api_key: str
    ai_base_url: str
    ai_model: str
    system_prompt: str
    default_city: str
    default_timezone: str
    history_limit: int
    schedule: dict[str, str]
    greeting_chat_id: int | None = None
    ai_models: tuple[str, ...] = (DEFAULT_MODEL,)
    allowed_chat_ids: frozenset[int] = frozenset()
    max_agent_steps: int = 5
    analysis_batch_size: int = 5
    analysis_idle_minutes: int = 10
    monitor_interval_hours: float = 3.0
    monitor_max_alerts_per_cycle: int = 3
    webhooks_config_path: str = "webhooks.json"
    allow_local_webhooks: bool = False
    pending_action_ttl_seconds: int = 600

    def is_chat_allowed(self, chat_id: int) -> bool:
        """Return True if allowlist is unset (testing mode) or chat_id is allowlisted."""
        return not self.allowed_chat_ids or chat_id in self.allowed_chat_ids

    @classmethod
    def from_env(cls) -> BotConfig:
        bot_token = os.getenv("BOT_TOKEN", "").strip()
        if not bot_token:
            raise ValueError("BOT_TOKEN environment variable is not set")

        ai_api_key = os.getenv("AI_API_KEY", "").strip()
        if not ai_api_key:
            raise ValueError("AI_API_KEY environment variable is not set")

        raw_chat_id = os.getenv("GREETING_CHAT_ID", "").strip()
        greeting_chat_id: int | None = None
        if raw_chat_id:
            try:
                greeting_chat_id = int(raw_chat_id)
            except ValueError:
                logger.warning("Invalid GREETING_CHAT_ID=%r; ignoring", raw_chat_id)

        ai_models = _parse_models()

        return cls(
            bot_token=bot_token,
            ai_api_key=ai_api_key,
            ai_base_url=os.getenv("AI_BASE_URL") or DEFAULT_BASE_URL,
            ai_model=ai_models[0],
            ai_models=ai_models,
            system_prompt=os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT,
            default_city=os.getenv("WEATHER_CITY") or DEFAULT_CITY,
            default_timezone=os.getenv("USER_TIMEZONE") or DEFAULT_TIMEZONE,
            history_limit=get_history_limit(),
            schedule=get_greeting_schedule(),
            greeting_chat_id=greeting_chat_id,
            allowed_chat_ids=_parse_chat_id_allowlist(),
            max_agent_steps=_parse_int("MAX_AGENT_STEPS", 5, minimum=1),
            analysis_batch_size=_parse_int("ANALYSIS_BATCH_SIZE", 5, minimum=1),
            analysis_idle_minutes=_parse_int("ANALYSIS_IDLE_MINUTES", 10, minimum=1),
            monitor_interval_hours=_parse_float("MONITOR_INTERVAL_HOURS", 3.0, minimum=0.25),
            monitor_max_alerts_per_cycle=_parse_int("MONITOR_MAX_ALERTS_PER_CYCLE", 3, minimum=1),
            webhooks_config_path=os.getenv("WEBHOOKS_CONFIG_PATH", "webhooks.json").strip() or "webhooks.json",
            allow_local_webhooks=_parse_bool("ALLOW_LOCAL_WEBHOOKS", False),
            pending_action_ttl_seconds=_parse_int("PENDING_ACTION_TTL_SECONDS", 600, minimum=60),
        )
