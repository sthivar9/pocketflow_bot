from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Callable

from juli.config import BotConfig
from juli.flows import LLMCallable, run_analysis_flow
from juli.memory import ConversationMemory
from juli.tools.news_stocks import search_news
from juli.tools.web import web_search

logger = logging.getLogger(__name__)

NewsSearchFn = Callable[..., list[dict[str, str]]]
WebSearchFn = Callable[..., list[dict[str, str]]]


def compute_alert_hash(title: str, url: str = "") -> str:
    key = (url.strip().lower() or title.strip().lower()).encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:32]


def should_analyze_chat(
    memory: ConversationMemory,
    chat_id: int,
    *,
    batch_size: int = 5,
    idle_minutes: int = 10,
    now_utc: datetime | None = None,
) -> bool:
    unanalyzed = memory.get_unanalyzed_messages(chat_id, limit=max(batch_size, 30))
    if not unanalyzed:
        return False
    if len(unanalyzed) >= batch_size:
        return True
    last_ts = memory.get_last_message_timestamp(chat_id)
    if last_ts is None:
        return False
    current = now_utc or datetime.now(timezone.utc)
    return (current - last_ts) >= timedelta(minutes=idle_minutes)


def analyze_chat_silently(
    memory: ConversationMemory,
    chat_id: int,
    config: BotConfig,
    *,
    llm_fn: LLMCallable | None = None,
    force: bool = False,
    now_utc: datetime | None = None,
) -> dict | None:
    if not config.is_chat_allowed(chat_id):
        return None
    if not memory.is_monitoring_enabled(chat_id):
        return None
    if not force and not should_analyze_chat(
        memory,
        chat_id,
        batch_size=config.analysis_batch_size,
        idle_minutes=config.analysis_idle_minutes,
        now_utc=now_utc,
    ):
        return None
    try:
        summary = run_analysis_flow(chat_id, memory, llm_fn=llm_fn)
        if summary.get("items") or summary.get("traits"):
            logger.info(
                "Silent analysis for chat_id=%s stored %d item(s) and %d trait(s)",
                chat_id,
                summary["items"],
                summary["traits"],
            )
        return summary
    except Exception:
        logger.exception("Silent conversation analysis failed for chat_id=%s", chat_id)
        return None


def collect_fresh_alerts_for_chat(
    memory: ConversationMemory,
    chat_id: int,
    *,
    max_alerts: int = 3,
    news_fn: NewsSearchFn = search_news,
    web_fn: WebSearchFn = web_search,
) -> list[dict[str, str]]:
    """Find up to max_alerts unseen news/event updates matching active monitored items."""
    if not memory.is_monitoring_enabled(chat_id):
        return []
    interests = memory.list_interests(chat_id, active_only=True)
    if not interests:
        return []

    sub = memory.get_subscriber(chat_id)
    city = sub["city"] if sub else ""
    fresh: list[dict[str, str]] = []

    for item in interests:
        if len(fresh) >= max_alerts:
            break
        category = item["category"]
        name = item["name"]
        query = item["query"] or name

        candidates: list[dict[str, str]] = []
        try:
            news_hits = news_fn(query, max_results=3)
            for h in news_hits:
                candidates.append(
                    {
                        "interest": name,
                        "category": category,
                        "title": h.get("title", ""),
                        "url": h.get("url", ""),
                        "snippet": h.get("source", ""),
                    }
                )
        except Exception:
            logger.warning("News check failed for interest=%r (chat_id=%s)", name, chat_id)

        if category in {"event", "place"} and len(candidates) < 2:
            ev_query = f"upcoming events {query} {city}".strip()
            try:
                web_hits = web_fn(ev_query, max_results=2)
                for h in web_hits:
                    candidates.append(
                        {
                            "interest": name,
                            "category": category,
                            "title": h.get("title", ""),
                            "url": h.get("url", ""),
                            "snippet": h.get("snippet", "")[:160],
                        }
                    )
            except Exception:
                logger.warning("Events check failed for interest=%r (chat_id=%s)", name, chat_id)

        for cand in candidates:
            title = cand["title"].strip()
            url = cand["url"].strip()
            if not title:
                continue
            item_hash = compute_alert_hash(title, url)
            if memory.has_seen_alert(chat_id, item_hash):
                continue
            memory.mark_alert_seen(chat_id, item_hash, title, url)
            fresh.append(cand)
            if len(fresh) >= max_alerts:
                break

    return fresh


def format_alert_message(alerts: list[dict[str, str]], *, chat_id: int = 0) -> str:
    """Format fresh proactive updates as a clean, varied Telegram card."""
    if not alerts:
        return ""
    from juli.formatter import format_card

    items: list[str] = []
    for item in alerts:
        emoji = {"event": "🎉", "place": "📍", "topic": "📰", "interest": "✨"}.get(
            item.get("category", "interest"), "✨"
        )
        title = item.get("title", "").strip()
        url = item.get("url", "").strip()
        interest = item.get("interest", "").strip()
        linked = f"[{title}]({url})" if url.startswith(("http://", "https://")) else title
        items.append(f"{emoji} **{interest}**: {linked}")

    return format_card(
        "Fresh Updates Spotted for You",
        [("Highlights", items)],
        chat_id=chat_id,
        category="proactive_alert",
        highlight="Picked these up quietly based on what we've chatted about!",
        footer="Say 'stop tracking <topic>' anytime to mute alerts.",
    )
