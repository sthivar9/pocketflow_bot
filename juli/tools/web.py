from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from juli.cache import get_cache, ttl_minutes_from_env
from juli.tools.http_pool import get_http_client
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout, redact_secrets, wrap_untrusted_content

logger = logging.getLogger(__name__)

MAX_PAGE_CHARS = 6000
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 1_500_000
DEFAULT_KEENABLE_BASE_URL = "https://api.keenable.ai"
DEFAULT_KEENABLE_TITLE = "JuliBot"
DEFAULT_KEENABLE_SNIPPET_MAX_LENGTH = 400


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def is_safe_url(url: str, *, allow_local: bool = False) -> tuple[bool, str]:
    """Validate URL scheme and reject private/loopback/link-local/reserved hosts (SSRF guard)."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Invalid URL."

    if parsed.scheme not in {"http", "https"}:
        return False, f"Blocked URL scheme {parsed.scheme!r}; only http/https are allowed."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "URL is missing a hostname."

    if allow_local:
        return True, ""

    if (
        hostname in {"localhost", "localhost.localdomain"}
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        return False, f"Blocked local hostname {hostname!r}."

    # Direct IP literal check (covers IPv4/IPv6 before DNS resolution).
    try:
        literal_ip = ipaddress.ip_address(hostname)
        if _is_disallowed_ip(literal_ip):
            return False, f"Blocked non-public IP address {hostname!r}."
        return True, ""
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False, f"Could not resolve hostname {hostname!r}."

    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if _is_disallowed_ip(ip):
            return False, f"Blocked non-public IP address for {hostname!r}."

    return True, ""


def _clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(int(value), maximum))


def keenable_search(
    query: str,
    *,
    max_results: int = 5,
    site: str | None = None,
    published_after: str | None = None,
    snippet_max_length: int = DEFAULT_KEENABLE_SNIPPET_MAX_LENGTH,
    api_key: str = "",
    base_url: str = DEFAULT_KEENABLE_BASE_URL,
    mode: str = "pro",
    app_title: str = DEFAULT_KEENABLE_TITLE,
    client: httpx.Client | None = None,
    timeout: httpx.Timeout | float | None = None,
) -> list[dict[str, str]]:
    """Search the web via Keenable AI (keyed /v1/search or keyless /v1/search/public)."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty")

    clean_base = (base_url or DEFAULT_KEENABLE_BASE_URL).strip().rstrip("/")
    parsed = urlparse(clean_base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid Keenable base URL: {clean_base!r}")

    key = (api_key or "").strip()
    endpoint = f"{clean_base}/v1/search" if key else f"{clean_base}/v1/search/public"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    else:
        headers["X-Keenable-Title"] = (app_title or DEFAULT_KEENABLE_TITLE).strip()

    clean_mode = (mode or "pro").strip().lower()
    if clean_mode not in {"pro", "realtime"}:
        clean_mode = "pro"

    payload: dict[str, object] = {
        "query": clean_query,
        "max_results": _clamp_int(max_results, 1, 50),
        "snippet_max_length": _clamp_int(snippet_max_length, 180, 10000),
    }
    if key:
        payload["mode"] = clean_mode
    if site and site.strip():
        payload["site"] = site.strip()
    if published_after and published_after.strip():
        payload["published_after"] = published_after.strip()

    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    active_client = client or get_http_client(timeout=active_timeout)
    try:
        resp = active_client.post(endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), (key,) if key else ())
        raise RuntimeError(f"Keenable search failed: {safe_msg}") from None
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass

    items = data.get("results") if isinstance(data, dict) else []
    results: list[dict[str, str]] = []
    if not isinstance(items, list):
        return results

    for item in items:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title") or "").strip(),
                "url": str(item.get("url") or "").strip(),
                "snippet": str(item.get("snippet") or "").strip(),
                "published_at": str(item.get("published_at") or "").strip(),
            }
        )
    return results


def ddgs_search(
    query: str,
    *,
    max_results: int = 5,
    timeout: int = 10,
    site: str | None = None,
) -> list[dict[str, str]]:
    """Search the web using DuckDuckGo (zero API key) with timeout guard."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty")
    if site and site.strip():
        clean_query = f"site:{site.strip()} {clean_query}"
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore

    results: list[dict[str, str]] = []
    with DDGS(timeout=timeout) as ddgs:
        for item in ddgs.text(clean_query, max_results=max(1, min(max_results, 10))):
            results.append(
                {
                    "title": str(item.get("title") or "").strip(),
                    "url": str(item.get("href") or item.get("url") or "").strip(),
                    "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
                }
            )
    return results


def web_search(
    query: str,
    *,
    max_results: int = 5,
    timeout: int = 10,
    site: str | None = None,
    published_after: str | None = None,
    provider: str | None = None,
    keenable_api_key: str | None = None,
    keenable_base_url: str | None = None,
    keenable_mode: str | None = None,
    snippet_max_length: int | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Search the web using Keenable AI (keyed or keyless) with automatic DuckDuckGo fallback."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty")

    # Cache identical searches briefly; only for pool-driven calls (no injected client).
    cache = get_cache("search")
    ttl = ttl_minutes_from_env("SEARCH_CACHE_TTL_MINUTES", 10)
    cache_key = (
        clean_query.casefold(),
        max_results,
        (site or "").strip().lower(),
        published_after or "",
        (provider if provider is not None else os.getenv("WEB_SEARCH_PROVIDER", "auto")).strip().lower(),
    )
    if client is None and ttl > 0:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    active_provider = (provider if provider is not None else os.getenv("WEB_SEARCH_PROVIDER", "auto")).strip().lower()
    if active_provider not in {"auto", "keenable", "ddgs"}:
        active_provider = "auto"

    if active_provider == "ddgs":
        results = ddgs_search(clean_query, max_results=max_results, timeout=timeout, site=site)
        if client is None and ttl > 0:
            cache.set(cache_key, results, ttl_seconds=ttl)
        return results

    active_key = (
        keenable_api_key if keenable_api_key is not None else os.getenv("KEENABLE_API_KEY", "")
    ).strip()
    active_base = (
        keenable_base_url if keenable_base_url is not None else os.getenv("KEENABLE_BASE_URL", DEFAULT_KEENABLE_BASE_URL)
    ).strip() or DEFAULT_KEENABLE_BASE_URL
    active_mode = (
        keenable_mode if keenable_mode is not None else os.getenv("KEENABLE_MODE", "pro")
    ).strip().lower() or "pro"
    if snippet_max_length is None:
        raw_snip = os.getenv("KEENABLE_SNIPPET_MAX_LENGTH", str(DEFAULT_KEENABLE_SNIPPET_MAX_LENGTH)).strip()
        try:
            active_snip = int(raw_snip)
        except ValueError:
            active_snip = DEFAULT_KEENABLE_SNIPPET_MAX_LENGTH
    else:
        active_snip = snippet_max_length

    try:
        results = keenable_search(
            clean_query,
            max_results=max_results,
            site=site,
            published_after=published_after,
            snippet_max_length=active_snip,
            api_key=active_key,
            base_url=active_base,
            mode=active_mode,
            client=client,
            timeout=make_http_timeout(connect=5.0, read=float(max(1, timeout))),
        )
        if client is None and ttl > 0:
            cache.set(cache_key, results, ttl_seconds=ttl)
        return results
    except Exception as exc:
        if active_provider == "keenable":
            raise
        safe_err = redact_secrets(str(exc), (active_key,) if active_key else ())
        logger.warning("Keenable search unavailable (%s); falling back to DuckDuckGo", safe_err)
        results = ddgs_search(clean_query, max_results=max_results, timeout=timeout, site=site)
        if client is None and ttl > 0:
            cache.set(cache_key, results, ttl_seconds=ttl)
        return results


def fetch_webpage(
    url: str,
    *,
    client: httpx.Client | None = None,
    max_chars: int = MAX_PAGE_CHARS,
    timeout: httpx.Timeout | float | None = None,
) -> str:
    """Fetch and extract readable text from an HTML or plain-text webpage safely."""
    current_url = url.strip()
    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    active_client = client or get_http_client(
        timeout=active_timeout,
        follow_redirects=False,
        headers={"User-Agent": "Mozilla/5.0 (compatible; JuliBot/1.0)"},
    )

    try:
        resp = None
        for _ in range(MAX_REDIRECTS + 1):
            ok, reason = is_safe_url(current_url)
            if not ok:
                raise ValueError(reason)
            resp = active_client.get(current_url)
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location")
                if not location:
                    raise ValueError("Redirect missing Location header.")
                current_url = urljoin(current_url, location)
                continue
            resp.raise_for_status()
            break
        else:
            raise ValueError("Too many redirects.")

        assert resp is not None
        content_length = resp.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > MAX_RESPONSE_BYTES:
            raise ValueError(f"Response too large ({int(content_length)} bytes; max {MAX_RESPONSE_BYTES}).")
        if len(resp.content) > MAX_RESPONSE_BYTES:
            raise ValueError(f"Response body exceeded max size ({MAX_RESPONSE_BYTES} bytes).")
        content_type = (resp.headers.get("content-type") or "").lower()
        if "text/html" not in content_type and "text/plain" not in content_type and content_type:
            raise ValueError(f"Unsupported content type: {content_type} (HTML/plain text only).")

        if "text/plain" in content_type:
            cleaned = re.sub(r"\s+", " ", resp.text).strip()
        else:
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            cleaned = "\n".join(lines)

        if not cleaned:
            return f"Page loaded ({current_url}), but no readable text was found."
        if len(cleaned) > max_chars:
            return f"{cleaned[:max_chars]}\n\n...[truncated to {max_chars} chars]"
        return cleaned
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def _handle_web_search(ctx: ToolContext, args: dict) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(ok=False, output="Missing required parameter 'query'.")
    max_results = int(args.get("max_results") or 5)
    site = str(args.get("site") or "").strip() or None
    published_after = str(args.get("published_after") or "").strip() or None
    cfg = ctx.config
    try:
        hits = web_search(
            query,
            max_results=max_results,
            site=site,
            published_after=published_after,
            provider=cfg.web_search_provider,
            keenable_api_key=cfg.keenable_api_key,
            keenable_base_url=cfg.keenable_base_url,
            keenable_mode=cfg.keenable_mode,
            snippet_max_length=cfg.keenable_snippet_max_length,
        )
    except Exception as exc:
        safe_err = redact_secrets(str(exc), (cfg.keenable_api_key,) if cfg.keenable_api_key else ())
        return ToolResult(ok=False, output=f"Web search timed out or failed: {safe_err}")
    if not hits:
        return ToolResult(ok=True, output=f"No search results found for '{query}'.")
    formatted = []
    for idx, h in enumerate(hits, start=1):
        pub_raw = h.get("published_at") or ""
        pub_note = f" ({pub_raw[:10]})" if len(pub_raw) >= 10 else ""
        formatted.append(f"{idx}. {h['title']}{pub_note}\n   URL: {h['url']}\n   {h['snippet']}")
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content("web_search", "\n".join(formatted)),
        untrusted_source="web_search",
    )


def _handle_read_webpage(_ctx: ToolContext, args: dict) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult(ok=False, output="Missing required parameter 'url'.")
    try:
        text = fetch_webpage(url)
    except Exception as exc:
        return ToolResult(ok=False, output=f"Could not read webpage safely: {exc}")
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content(f"webpage:{url}", text),
        untrusted_source=f"webpage:{url}",
    )


def register_web_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="web_search",
            description=(
                "Search the web using Keenable AI (with DuckDuckGo fallback) for up-to-date facts, events, or links. "
                "Supports optional site restriction (e.g. 'python.org') and recency filter published_after (e.g. '7d' or '2026-12-01')."
            ),
            parameters={
                "query": "string (required)",
                "max_results": "int (optional, default 5)",
                "site": "string (optional, single domain like 'github.com')",
                "published_after": "string (optional, e.g. '7d', '30d', or 'YYYY-MM-DD')",
            },
            handler=_handle_web_search,
            status_label="🔍 Searching the web...",
            untrusted_output=True,
        )
    )
    registry.register(
        ToolSpec(
            name="read_webpage",
            description="Read readable text from an http/https HTML or plain-text webpage URL.",
            parameters={"url": "string (required)"},
            handler=_handle_read_webpage,
            status_label="📄 Reading webpage...",
            untrusted_output=True,
        )
    )
