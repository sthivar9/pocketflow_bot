from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Awaitable, Callable

from juli.config import BotConfig
from juli.initiative.eligibility import check_initiative_eligibility
from juli.initiative.planner import InitiativeCandidate, build_candidates_for_chat
from juli.memory import ConversationMemory

logger = logging.getLogger(__name__)

SendFn = Callable[[int, str, str, str], Awaitable[bool]]


async def deliver_next_initiative(
    memory: ConversationMemory,
    config: BotConfig,
    chat_id: int,
    send_fn: SendFn,
    *,
    now_utc: datetime | None = None,
    bypass_caps: bool = False,
) -> tuple[bool, str, InitiativeCandidate | None]:
    """Check eligibility, atomically reserve a slot, deliver via outbox, and finalize state."""
    now = now_utc or datetime.now(timezone.utc)
    elig = check_initiative_eligibility(memory, config, chat_id, now_utc=now, bypass_caps=bypass_caps)
    if not elig.eligible:
        return False, elig.reason, None

    candidates = build_candidates_for_chat(memory, chat_id, now_utc=now)
    if not candidates:
        return False, "no_candidates", None

    candidate = candidates[0]
    if not bypass_caps:
        reserved, reason = memory.reserve_initiative_slot(
            chat_id,
            candidate.candidate_key,
            candidate.source,
            candidate.summary,
            max_per_day=config.initiative_max_per_day,
            min_gap_hours=config.initiative_min_gap_hours,
            max_unanswered=config.initiative_max_unanswered,
            now_utc=now,
        )
        if not reserved:
            return False, reason, None
    else:
        # User-requested test message uses a fresh key without touching unanswered caps if failed.
        test_key = f"{candidate.candidate_key}:test:{int(now.timestamp())}"
        candidate = InitiativeCandidate(
            candidate_key=test_key,
            source="test",
            summary="User-requested /nudge test",
            message=candidate.message,
        )

    try:
        sent = await send_fn(chat_id, candidate.message, "initiative", candidate.candidate_key)
    except Exception as exc:
        logger.exception("Initiative delivery failed for chat_id=%s", chat_id)
        if not bypass_caps:
            memory.finalize_initiative_delivery(chat_id, candidate.candidate_key, sent=False, error=str(exc), now_utc=now)
        return False, "delivery_error", candidate

    if not bypass_caps:
        memory.finalize_initiative_delivery(
            chat_id,
            candidate.candidate_key,
            sent=sent,
            error="" if sent else "send_returned_false",
            now_utc=now,
        )
    return sent, "sent" if sent else "delivery_failed", candidate
