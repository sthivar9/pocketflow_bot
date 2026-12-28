from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from juli.memory import ConversationMemory


@dataclass(frozen=True)
class InitiativeCandidate:
    candidate_key: str
    source: str
    summary: str
    message: str


def _make_key(chat_id: int, source: str, ref: str) -> str:
    digest = hashlib.sha256(f"{chat_id}:{source}:{ref}".encode("utf-8")).hexdigest()[:16]
    return f"init:{chat_id}:{source}:{digest}"


def build_candidates_for_chat(
    memory: ConversationMemory,
    chat_id: int,
    *,
    now_utc: datetime | None = None,
) -> list[InitiativeCandidate]:
    """Generate grounded, non-spammy proactive message candidates from user data."""
    now = now_utc or datetime.now(timezone.utc)
    day_key = now.strftime("%Y-%m-%d")
    candidates: list[InitiativeCandidate] = []

    # 1. Explicit follow-up facts (e.g. key contains "follow_up" or "followup").
    for fact in memory.list_facts(chat_id):
        key_low = str(fact.get("key") or "").lower()
        if "follow_up" in key_low or "followup" in key_low:
            ckey = _make_key(chat_id, "followup", f"{fact['id']}:{day_key}")
            if not memory.has_initiative_candidate(ckey):
                candidates.append(
                    InitiativeCandidate(
                        candidate_key=ckey,
                        source="followup",
                        summary=f"Follow up on {fact['key']}",
                        message=f"Quick check-in on **{fact['key']}**: {fact['value']}\nNeed a hand with it? 😊",
                    )
                )

    # 2. Active unfinished to-dos.
    todos = memory.list_todos(chat_id, include_done=False)
    if todos:
        top = todos[0]
        ckey = _make_key(chat_id, "todo", f"{top['id']}:{day_key}")
        if not memory.has_initiative_candidate(ckey):
            candidates.append(
                InitiativeCandidate(
                    candidate_key=ckey,
                    source="todo",
                    summary=f"Unfinished todo #{top['id']}",
                    message=(
                        f"Gentle nudge — you still have this on your list: **{top['task']}** (`#{top['id']}`).\n"
                        "Want help breaking it down, or should I leave it for later? ✨"
                    ),
                )
            )

    # 3. Low-frequency optional casual check-in (fallback only).
    ckey = _make_key(chat_id, "checkin", day_key)
    if not memory.has_initiative_candidate(ckey):
        candidates.append(
            InitiativeCandidate(
                candidate_key=ckey,
                source="checkin",
                summary="Daily casual check-in",
                message="Hope your day is going smoothly! 😊 Anything on your mind I can help with today?",
            )
        )

    return candidates
