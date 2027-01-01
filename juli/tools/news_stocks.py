from __future__ import annotations

import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import httpx
import yfinance as yf

from juli.cache import get_cache, ttl_minutes_from_env
from juli.tools.http_pool import get_http_client
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout, wrap_untrusted_content

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"


def search_news(
    query: str,
    *,
    max_results: int = 5,
    client: httpx.Client | None = None,
    timeout: httpx.Timeout | float | None = None,
) -> list[dict[str, str]]:
    """Fetch latest news headlines via Google News RSS (free, zero API key)."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("News query cannot be empty")

    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    active_client = client or get_http_client(
        timeout=active_timeout,
        headers={"User-Agent": "Mozilla/5.0 (compatible; JuliBot/1.0)"},
    )

    # Identical queries (e.g. same interest across chats, or repeated cycles) hit cache.
    cache = get_cache("news")
    ttl = ttl_minutes_from_env("SEARCH_CACHE_TTL_MINUTES", 10)
    cache_key = (clean_query.casefold(), max_results)
    if client is None and ttl > 0:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    try:
        url = f"{GOOGLE_NEWS_RSS_URL}?q={quote_plus(clean_query)}&hl=en-IN&gl=IN&ceid=IN:en"
        resp = active_client.get(url)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[dict[str, str]] = []
        for elem in root.findall("./channel/item")[: max(1, min(max_results, 10))]:
            title = (elem.findtext("title") or "").strip()
            link = (elem.findtext("link") or "").strip()
            pub_date = (elem.findtext("pubDate") or "").strip()
            source_elem = elem.find("source")
            source = (source_elem.text or "").strip() if source_elem is not None else ""
            if title:
                items.append(
                    {
                        "title": title,
                        "url": link,
                        "pub_date": pub_date,
                        "source": source,
                    }
                )
        if client is None and ttl > 0:
            cache.set(cache_key, items, ttl_seconds=ttl)
        return items
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def _resolve_ticker_candidates(symbol: str) -> list[str]:
    clean = symbol.strip().upper()
    if not clean:
        raise ValueError("Stock symbol cannot be empty")
    if "." in clean or clean.startswith("^"):
        return [clean]
    return [f"{clean}.NS", clean, f"{clean}.BO"]


def get_stock_price(
    symbol: str,
    *,
    ticker_factory=yf.Ticker,
) -> dict[str, str | float]:
    """Fetch latest stock quote & day change via yfinance (supports NSE .NS, BSE .BO, global)."""
    candidates = _resolve_ticker_candidates(symbol)
    last_error: Exception | None = None

    for candidate in candidates:
        try:
            ticker = ticker_factory(candidate)
            hist = ticker.history(period="5d", timeout=10)
            if hist is None or hist.empty:
                continue
            closes = hist["Close"].dropna()
            if closes.empty:
                continue
            latest = float(closes.iloc[-1])
            prev = float(closes.iloc[-2]) if len(closes) >= 2 else latest
            change = latest - prev
            change_pct = (change / prev * 100.0) if prev else 0.0
            day_high = float(hist["High"].iloc[-1]) if "High" in hist else latest
            day_low = float(hist["Low"].iloc[-1]) if "Low" in hist else latest
            currency = "INR" if candidate.endswith((".NS", ".BO")) else "USD"
            try:
                meta = getattr(ticker, "history_metadata", None)
                if isinstance(meta, dict) and meta.get("currency"):
                    currency = str(meta["currency"])
            except Exception:
                pass
            return {
                "symbol": candidate,
                "currency": currency,
                "price": round(latest, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
                "day_high": round(day_high, 2),
                "day_low": round(day_low, 2),
            }
        except TypeError:
            # Handle custom test doubles whose history() doesn't accept timeout kwarg.
            try:
                ticker = ticker_factory(candidate)
                hist = ticker.history(period="5d")
                if hist is None or hist.empty:
                    continue
                closes = hist["Close"].dropna()
                if closes.empty:
                    continue
                latest = float(closes.iloc[-1])
                prev = float(closes.iloc[-2]) if len(closes) >= 2 else latest
                change = latest - prev
                change_pct = (change / prev * 100.0) if prev else 0.0
                day_high = float(hist["High"].iloc[-1]) if "High" in hist else latest
                day_low = float(hist["Low"].iloc[-1]) if "Low" in hist else latest
                currency = "INR" if candidate.endswith((".NS", ".BO")) else "USD"
                return {
                    "symbol": candidate,
                    "currency": currency,
                    "price": round(latest, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "day_high": round(day_high, 2),
                    "day_low": round(day_low, 2),
                }
            except Exception as exc:
                last_error = exc
        except Exception as exc:
            last_error = exc

    if last_error:
        raise ValueError(f"Could not fetch stock data for {symbol!r}: {last_error}")
    raise ValueError(f"No stock data found for {symbol!r}. Try appending .NS (NSE) or .BO (BSE).")


def _handle_get_news(_ctx: ToolContext, args: dict) -> ToolResult:
    query = str(args.get("query") or "India top news").strip()
    max_results = int(args.get("max_results") or 5)
    try:
        items = search_news(query, max_results=max_results)
    except Exception as exc:
        return ToolResult(ok=False, output=f"News fetch timed out or failed: {exc}")
    if not items:
        return ToolResult(ok=True, output=f"No recent news found for '{query}'.")
    lines = []
    for idx, item in enumerate(items, start=1):
        meta = " | ".join(p for p in [item["source"], item["pub_date"]] if p)
        lines.append(f"{idx}. {item['title']}\n   {meta}\n   {item['url']}")
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content("google_news_rss", "\n".join(lines)),
        untrusted_source="google_news_rss",
    )


def _handle_get_stock(_ctx: ToolContext, args: dict) -> ToolResult:
    symbol = str(args.get("symbol") or "").strip()
    if not symbol:
        return ToolResult(ok=False, output="Missing required parameter 'symbol'.")
    try:
        quote = get_stock_price(symbol)
    except Exception as exc:
        return ToolResult(ok=False, output=f"Stock lookup failed: {exc}")
    sign = "+" if float(quote["change"]) >= 0 else ""
    cur_sym = "₹" if quote["currency"] == "INR" else f"{quote['currency']} "
    return ToolResult(
        ok=True,
        output=(
            f"{quote['symbol']}: {cur_sym}{quote['price']:.2f} "
            f"({sign}{quote['change']:.2f}, {sign}{quote['change_pct']:.2f}%) | "
            f"Day range: {cur_sym}{quote['day_low']:.2f}–{cur_sym}{quote['day_high']:.2f}"
        ),
    )


def register_news_stock_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="get_latest_news",
            description="Fetch latest news headlines for any topic, company, city, or event using Google News RSS.",
            parameters={"query": "string (required)", "max_results": "int (optional, default 5)"},
            handler=_handle_get_news,
            status_label="📰 Fetching latest news...",
            untrusted_output=True,
        )
    )
    registry.register(
        ToolSpec(
            name="get_stock_price",
            description="Get latest stock price and daily change for Indian stocks (NSE .NS / BSE .BO) or global tickers.",
            parameters={"symbol": "string (required, e.g. RELIANCE, TCS.NS, AAPL)"},
            handler=_handle_get_stock,
            status_label="📈 Checking stock price...",
        )
    )
