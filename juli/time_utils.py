from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from juli.config import DEFAULT_TIMEZONE

PERIOD_CARE_GUIDANCE: dict[str, str] = {
    "morning": (
        "It is morning. Be cheerful and check or remind the user to have a good breakfast "
        "and start their day hydrated."
    ),
    "afternoon": (
        "It is afternoon. Warmly ask or confirm whether the user has had lunch yet."
    ),
    "evening": (
        "It is evening. Ask how their day went and gently check on their dinner plans."
    ),
    "night": (
        "It is night. Warmly confirm whether the user has had dinner and encourage them "
        "to wind down, go to bed, and get some good sleep."
    ),
}

PERIOD_GREETING_FALLBACKS: dict[str, str] = {
    "morning": "Good morning! ☀️ Did you have breakfast yet? Hope you have a wonderful day ahead!",
    "afternoon": "Good afternoon! 🌤️ Just checking in — have you had your lunch yet?",
    "evening": "Good evening! 🌆 Hope your day went well! What's the plan for dinner?",
    "night": "Good night! 🌙 Hope you had dinner. It's getting late — time to wind down and get some sleep!",
}


def get_local_now(tz_name: str | None = None) -> datetime:
    """Return current timezone-aware datetime, falling back to DEFAULT_TIMEZONE."""
    candidate = tz_name or DEFAULT_TIMEZONE
    try:
        tz = ZoneInfo(candidate)
    except Exception:
        tz = ZoneInfo(DEFAULT_TIMEZONE)
    return datetime.now(tz)


def get_current_period(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def get_care_guidance(period: str) -> str:
    return PERIOD_CARE_GUIDANCE.get(period, PERIOD_CARE_GUIDANCE["afternoon"])


def format_timezone_label(tz_name: str | None = None) -> str:
    """Return a friendly display label for common timezones (e.g. Asia/Kolkata -> IST)."""
    name = tz_name or DEFAULT_TIMEZONE
    if name in {"Asia/Kolkata", "Asia/Calcutta"}:
        return "IST"
    return name


def format_time_context(
    now: datetime | None = None,
    tz_name: str | None = None,
    *,
    city: str | None = None,
) -> str:
    """Build a concise time-and-profile system note for Juli's LLM calls."""
    current = now or get_local_now(tz_name)
    period = get_current_period(current.hour)
    tz_label = format_timezone_label(tz_name or str(current.tzinfo) or DEFAULT_TIMEZONE)
    formatted = current.strftime("%A, %B %d, %Y at %I:%M %p")
    care_note = get_care_guidance(period)
    city_note = f" The user's saved city is {city}." if city else ""
    return (
        f"Current local time for the user: {formatted} {tz_label} ({period}). "
        f"Always refer to the timezone as '{tz_label}', never 'Asia/Kolkata' or 'Kolkata time'."
        f"{city_note} {care_note} "
        "Remember details from the conversation history above and use friendly emojis naturally."
    )
