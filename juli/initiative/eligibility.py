from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from juli.config import BotConfig
from juli.memory import ConversationMemory
from juli.time_utils import get_local_now, is_in_quiet_hours


@dataclass(frozen=True)
class EligibilityResult:
    eligible: bool
    reason: str = "ok"


def check_initiative_eligibility(
    memory: ConversationMemory,
    config: BotConfig,
    chat_id: int,
    *,
    now_utc: datetime | None = None,
    bypass_caps: bool = False,
) -> EligibilityResult:
    """Evaluate opt-in, allowlist, privacy, quiet hours, daily cap, min gap, and unanswered count."""
    if not config.is_chat_allowed(chat_id):
        return EligibilityResult(False, "not_authorized")

    settings = memory.get_initiative_settings(chat_id, default_enabled=config.initiative_enabled_default)
    if not bypass_caps and not settings["enabled"]:
        return EligibilityResult(False, "not_opted_in")

    if not bypass_caps and not memory.is_monitoring_enabled(chat_id):
        return EligibilityResult(False, "privacy_paused")

    if bypass_caps:
        return EligibilityResult(True, "user_requested")

    sub = memory.get_subscriber(chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    now = now_utc or datetime.now(timezone.utc)
    now_local = now.astimezone(get_local_now(tz_name).tzinfo)

    if is_in_quiet_hours(now_local, config.initiative_quiet_hours_start, config.initiative_quiet_hours_end):
        return EligibilityResult(False, "quiet_hours")

    if settings["unanswered_count"] >= config.initiative_max_unanswered:
        return EligibilityResult(False, "unanswered_limit")

    freq = settings["frequency"]
    daily_cap = 1 if freq == "low" else config.initiative_max_per_day
    min_gap_hours = max(config.initiative_min_gap_hours, 12.0) if freq == "low" else config.initiative_min_gap_hours

    if settings["last_sent_at"]:
        try:
            last_dt = datetime.fromisoformat(str(settings["last_sent_at"]).replace("Z", "+00:00"))
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
            if (now - last_dt).total_seconds() < min_gap_hours * 3600.0:
                return EligibilityResult(False, "min_gap")
        except ValueError:
            pass

    sent_today = memory.count_initiative_sent_today(chat_id=chat_id, day_prefix=now.strftime("%Y-%m-%d"))
    if sent_today >= daily_cap:
        return EligibilityResult(False, "daily_cap")

    return EligibilityResult(True, "ok")
