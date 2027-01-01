from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

import httpx

from juli.formatter import format_card
from juli.time_utils import get_local_now
from juli.tools.github_tool import fetch_recent_major_releases
from juli.tools.http_pool import get_http_client
from juli.tools.news_stocks import search_news
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout, wrap_untrusted_content

logger = logging.getLogger(__name__)

WIKIMEDIA_ON_THIS_DAY_URL = "https://api.wikimedia.org/feed/v1/wikipedia/en/onthisday/all"
HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search_by_date"

_EXAM_KEYWORDS_RE = re.compile(
    r"\b(invent|discover|patent|launch|inaugurat|found|establish|treaty|constitution|"
    r"independ|republic|first|nobel|space|satellite|mission|railway|bridge|dam|award|"
    r"india|parliament|president|prime minister|unesco|summit|act)\b",
    re.IGNORECASE,
)


def _pick_exam_events(events: list[dict], *, limit: int = 4) -> list[dict]:
    """Prioritize inventions, inaugurations, India milestones, and exam-relevant GK events."""
    scored: list[tuple[int, dict]] = []
    for item in events:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        matches = _EXAM_KEYWORDS_RE.findall(text)
        score = len(set(m.lower() for m in matches))
        if "india" in text.lower():
            score += 2
        if any(k in text.lower() for k in ("invent", "discover", "inaugurat", "first ")):
            score += 2
        scored.append((score, {"year": item.get("year"), "text": text}))
    scored.sort(key=lambda pair: (pair[0], -(pair[1]["year"] or 0)), reverse=True)
    return [ev for _, ev in scored[:limit]]


def fetch_on_this_day(
    now: datetime | None = None,
    *,
    client: httpx.Client | None = None,
    news_fn=search_news,
) -> dict:
    """Fetch today's special days, festivals, historical events, inventions & exam GK."""
    current = now or get_local_now()
    mm = f"{current.month:02d}"
    dd = f"{current.day:02d}"
    date_label = current.strftime("%B %d")

    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=5.0, read=10.0),
        headers={"User-Agent": "JuliBot/1.0 (https://github.com/sthivar9/pocketflow_bot)"},
    )

    holidays: list[str] = []
    exam_events: list[dict] = []
    notable_births: list[str] = []
    india_highlights: list[str] = []

    try:
        try:
            resp = active_client.get(f"{WIKIMEDIA_ON_THIS_DAY_URL}/{mm}/{dd}")
            resp.raise_for_status()
            payload = resp.json()

            for h in (payload.get("holidays") or [])[:4]:
                txt = str(h.get("text") or "").strip()
                if txt:
                    holidays.append(txt)

            combined_events = list(payload.get("selected") or []) + list(payload.get("events") or [])
            exam_events = _pick_exam_events(combined_events, limit=4)

            for b in (payload.get("births") or [])[:2]:
                year = b.get("year")
                txt = str(b.get("text") or "").strip()
                if txt:
                    notable_births.append(f"{year}: {txt}" if year else txt)
        except Exception as exc:
            logger.warning("Wikimedia On This Day fetch failed: %s", exc)

        # Supplement with India-specific festivals, observances & inaugurations (best effort).
        try:
            rss_hits = news_fn(
                f'("{date_label}" OR today) (festival OR "special day" OR inauguration OR "National Day") India',
                max_results=3,
            )
            for hit in rss_hits[:2]:
                title = str(hit.get("title") or "").strip()
                if title:
                    india_highlights.append(title)
        except Exception as exc:
            logger.debug("India special-day RSS supplement skipped: %s", exc)

        return {
            "date_label": date_label,
            "holidays": holidays,
            "events": exam_events,
            "births": notable_births,
            "india_highlights": india_highlights,
        }
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def format_on_this_day_text(data: dict, *, chat_id: int = 0) -> str:
    """Format On This Day GK data as a crisp, varied Telegram card."""
    date_label = data.get("date_label") or "Today"
    sections: list[tuple[str, list[str]]] = []

    if data.get("holidays"):
        sections.append(("🎉 Special Days & Festivals", list(data["holidays"][:3])))

    if data.get("india_highlights"):
        sections.append(("🇮🇳 Today in India (Events & Inaugurations)", list(data["india_highlights"][:2])))

    if data.get("events"):
        ev_lines = [f"**{e['year']}** — {e['text']}" if e.get("year") else e["text"] for e in data["events"][:4]]
        sections.append(("🏛️ On This Day (Exam GK & Inventions)", ev_lines))

    if data.get("births"):
        sections.append(("🎂 Notable Births", list(data["births"][:2])))

    if not sections:
        return ""

    return format_card(
        f"Today in History & GK — {date_label}",
        sections,
        chat_id=chat_id,
        category="on_this_day",
        highlight="Handy daily capsule for observances, inventions, inaugurations & exam prep!",
        footer="Ask me anytime with /today 📚",
    )


def fetch_hn_releases(
    *,
    max_items: int = 5,
    within_hours: int = 30,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Fetch popular recent software launches/releases from Hacker News Algolia API."""
    since_ts = int((datetime.now(timezone.utc) - timedelta(hours=within_hours)).timestamp())
    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=4.0, read=7.0),
        headers={"User-Agent": "JuliBot/1.0"},
    )
    try:
        resp = active_client.get(
            HN_ALGOLIA_URL,
            params={
                "query": "release OR launched OR announces OR v2 OR v3",
                "tags": "story",
                "numericFilters": f"created_at_i>{since_ts},points>25",
                "hitsPerPage": max(5, max_items * 2),
            },
        )
        resp.raise_for_status()
        hits = resp.json().get("hits") or []
        results: list[dict] = []
        for h in hits:
            title = str(h.get("title") or "").strip()
            url = str(h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}").strip()
            if title:
                results.append(
                    {
                        "title": title,
                        "source": "Hacker News",
                        "url": url,
                        "summary": f"{h.get('points', 0)} pts",
                    }
                )
        return results[:max_items]
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def fetch_today_releases(
    *,
    max_items: int = 5,
    github_token: str | None = None,
    github_fn=fetch_recent_major_releases,
    hn_fn=fetch_hn_releases,
    news_fn=search_news,
) -> list[dict]:
    """Collect and deduplicate today's major software & product releases (strictly <= max_items)."""
    cap = max(1, min(max_items, 5))
    collected: list[dict] = []

    try:
        collected.extend(github_fn(max_items=cap, token=github_token))
    except Exception as exc:
        logger.debug("GitHub releases source failed: %s", exc)

    try:
        collected.extend(hn_fn(max_items=cap))
    except Exception as exc:
        logger.debug("Hacker News releases source failed: %s", exc)

    try:
        news_hits = news_fn(
            '("software release" OR "product launch" OR "major update" OR "announces") when:1d',
            max_results=cap,
        )
        for h in news_hits:
            collected.append(
                {
                    "title": str(h.get("title") or "").strip(),
                    "source": str(h.get("source") or "News").strip(),
                    "url": str(h.get("url") or "").strip(),
                    "summary": "",
                }
            )
    except Exception as exc:
        logger.debug("Google News releases source failed: %s", exc)

    deduped: list[dict] = []
    seen: set[str] = set()
    for item in collected:
        title = item.get("title", "").strip()
        if not title:
            continue
        key = re.sub(r"\W+", "", title.lower())[:60]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= cap:
            break

    return deduped


def format_releases_text(releases: list[dict], *, date_label: str = "", chat_id: int = 0) -> str:
    """Format major software/product releases strictly point-wise (max 5)."""
    if not releases:
        return ""
    capped = releases[:5]
    items: list[str] = []
    for rel in capped:
        title = rel.get("title", "").strip()
        url = rel.get("url", "").strip()
        source = rel.get("source", "").strip()
        linked = f"[{title}]({url})" if url.startswith(("http://", "https://")) else f"**{title}**"
        meta = f" *({source})*" if source else ""
        items.append(f"{linked}{meta}")

    heading = f"Major Software & Product Releases — {date_label}" if date_label else "Today's Major Software & Product Releases"
    return format_card(
        heading,
        [("🚀 Top Releases (max 5)", items)],
        chat_id=chat_id,
        category="releases",
        highlight="Quick nightly tech roundup before you wind down 🌙",
        footer="Type /releases anytime for the latest drop!",
    )


def _handle_on_this_day(ctx: ToolContext, _args: dict) -> ToolResult:
    data = fetch_on_this_day(ctx.now)
    card = format_on_this_day_text(data, chat_id=ctx.chat_id)
    if not card:
        return ToolResult(ok=True, output="No special day or On This Day records were available right now.")
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content("wikimedia_on_this_day", card),
        untrusted_source="wikimedia_on_this_day",
    )


def _handle_today_releases(ctx: ToolContext, args: dict) -> ToolResult:
    max_items = min(5, max(1, int(args.get("max_items") or 5)))
    releases = fetch_today_releases(max_items=max_items, github_token=ctx.config.github_token or None)
    if not releases:
        return ToolResult(ok=True, output="No major software or product releases found in the last 24–36 hours.")
    lines = []
    for idx, rel in enumerate(releases, start=1):
        lines.append(f"{idx}. {rel['title']} ({rel.get('source', '')}) — {rel.get('url', '')}")
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content("daily_releases", "\n".join(lines)),
        untrusted_source="daily_releases",
    )


def register_daily_brief_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="get_on_this_day",
            description="Get today's special day, festivals, historical events, inventions, inaugurations, and exam-relevant GK.",
            parameters={},
            handler=_handle_on_this_day,
            status_label="📚 Checking today's history & special days...",
            untrusted_output=True,
        )
    )
    registry.register(
        ToolSpec(
            name="get_today_releases",
            description="Get today's major software and product releases from GitHub, Hacker News, and tech news (point-wise, max 5).",
            parameters={"max_items": "int (optional, max 5)"},
            handler=_handle_today_releases,
            status_label="🚀 Gathering today's major releases...",
            untrusted_output=True,
        )
    )
