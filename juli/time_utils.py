from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Sequence
from zoneinfo import ZoneInfo

from croniter import croniter

from juli.config import DEFAULT_TIMEZONE

PERIOD_CARE_GUIDANCE: dict[str, str] = {
    "morning": (
        "It is morning. Be cheerful and check or remind the user to have a good breakfast 🍳 "
        "and start their day hydrated."
    ),
    "afternoon": (
        "It is afternoon. Warmly ask or confirm whether the user has had lunch yet 🍽️."
    ),
    "evening": (
        "It is evening. Ask how their day went and gently check on their dinner plans 🌆."
    ),
    "night": (
        "It is night. Warmly confirm whether the user has had dinner and encourage them "
        "to wind down, go to bed, and get some good sleep 🌙."
    ),
}

PERIOD_GREETING_FALLBACKS: dict[str, str] = {
    "morning": "Good morning! ☀️ Did you have breakfast yet? Hope you have a wonderful day ahead!",
    "afternoon": "Good afternoon! 🌤️ Just checking in — have you had your lunch yet?",
    "evening": "Good evening! 🌆 Hope your day went well! What's the plan for dinner?",
    "night": "Good night! 🌙 Hope you had dinner. It's getting late — time to wind down and get some sleep!",
}

WEEKDAY_MAP: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}


def get_zone(tz_name: str | None = None) -> ZoneInfo:
    candidate = tz_name or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(candidate)
    except Exception:
        return ZoneInfo(DEFAULT_TIMEZONE)


def get_local_now(tz_name: str | None = None) -> datetime:
    """Return current timezone-aware datetime, falling back to DEFAULT_TIMEZONE."""
    return datetime.now(get_zone(tz_name))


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
    facts: Sequence[dict] | None = None,
    personality_traits: Sequence[dict] | None = None,
) -> str:
    """Build a concise time, city, memory, and personality system note for Juli."""
    current = now or get_local_now(tz_name)
    period = get_current_period(current.hour)
    tz_label = format_timezone_label(tz_name or str(current.tzinfo) or DEFAULT_TIMEZONE)
    formatted = current.strftime("%A, %B %d, %Y at %I:%M %p")
    care_note = get_care_guidance(period)

    parts = [
        f"Current local time for the user: {formatted} {tz_label} ({period}).",
        f"Always refer to the timezone as '{tz_label}', never 'Asia/Kolkata' or 'Kolkata time'.",
    ]
    if city:
        parts.append(f"The user's saved city is {city}.")
    parts.append(care_note)

    if facts:
        fact_lines = "; ".join(f"{f['key']}: {f['value']}" for f in facts[:20])
        parts.append(f"Long-term remembered facts about the user: {fact_lines}.")

    if personality_traits:
        trait_lines = "; ".join(
            f"{t['trait']} ({t['detail']})" if t.get("detail") else str(t["trait"])
            for t in personality_traits[:12]
        )
        parts.append(
            f"Subtly adapt your tone to match what you've quietly noticed about the user: {trait_lines}. "
            "Do NOT abruptly reveal you analyzed them unless they ask."
        )

    parts.append("Remember details from the conversation history above and use friendly emojis naturally.")
    return " ".join(parts)


def _parse_hhmm(value: str) -> tuple[int, int]:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time format, got {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return hour, minute


def compute_next_run(
    schedule_type: str,
    schedule_value: str,
    tz_name: str = DEFAULT_TIMEZONE,
    *,
    after: datetime | None = None,
) -> datetime | None:
    """Compute the next UTC run time for once, daily, weekdays, weekly, or cron schedules."""
    tz = get_zone(tz_name)
    base_utc = (after.astimezone(timezone.utc) if after else datetime.now(timezone.utc))
    base_local = base_utc.astimezone(tz)
    stype = schedule_type.strip().lower()
    sval = schedule_value.strip()

    if stype == "once":
        raw = sval[:-1] + "+00:00" if sval.endswith("Z") else sval
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt.astimezone(timezone.utc)

    if stype == "daily":
        hour, minute = _parse_hhmm(sval)
        candidate = base_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= base_local:
            candidate += timedelta(days=1)
        return candidate.astimezone(timezone.utc)

    if stype == "weekdays":
        hour, minute = _parse_hhmm(sval)
        candidate = base_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= base_local:
            candidate += timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate += timedelta(days=1)
        return candidate.astimezone(timezone.utc)

    if stype == "weekly":
        tokens = sval.split()
        if len(tokens) != 2:
            raise ValueError(
                f"Weekly schedule expects '<weekday> <HH:MM>' (e.g. 'MON 09:00'), got {sval!r}"
            )
        day_token, time_token = tokens[0].lower(), tokens[1]
        if day_token.isdigit():
            target_weekday = int(day_token) % 7
        elif day_token in WEEKDAY_MAP:
            target_weekday = WEEKDAY_MAP[day_token]
        else:
            raise ValueError(f"Unknown weekday {tokens[0]!r}")
        hour, minute = _parse_hhmm(time_token)
        days_ahead = (target_weekday - base_local.weekday()) % 7
        candidate = (base_local + timedelta(days=days_ahead)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if candidate <= base_local:
            candidate += timedelta(days=7)
        return candidate.astimezone(timezone.utc)

    if stype == "cron":
        if not croniter.is_valid(sval):
            raise ValueError(f"Invalid cron expression: {sval!r}")
        next_local = croniter(sval, base_local).get_next(datetime)
        if next_local.tzinfo is None:
            next_local = next_local.replace(tzinfo=tz)
        return next_local.astimezone(timezone.utc)

    raise ValueError(
        f"Unsupported schedule_type {schedule_type!r}; use once, daily, weekdays, weekly, or cron"
    )


def format_utc_for_display(utc_iso: str, tz_name: str = DEFAULT_TIMEZONE) -> str:
    """Format a stored UTC ISO timestamp in the user's local timezone with friendly label."""
    raw = utc_iso[:-1] + "+00:00" if utc_iso.endswith("Z") else utc_iso
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_dt = dt.astimezone(get_zone(tz_name))
    tz_label = format_timezone_label(tz_name)
    return f"{local_dt.strftime('%Y-%m-%d %I:%M %p')} {tz_label}"


def is_in_quiet_hours(now_local: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    """Return True if now_local falls within [start_hhmm, end_hhmm), supporting overnight wrap."""
    sh, sm = _parse_hhmm(start_hhmm)
    eh, em = _parse_hhmm(end_hhmm)
    current_minutes = now_local.hour * 60 + now_local.minute
    start_minutes = sh * 60 + sm
    end_minutes = eh * 60 + em

    if start_minutes == end_minutes:
        return False
    if start_minutes < end_minutes:
        return start_minutes <= current_minutes < end_minutes
    # Overnight window (e.g. 23:00 -> 07:00)
    return current_minutes >= start_minutes or current_minutes < end_minutes
