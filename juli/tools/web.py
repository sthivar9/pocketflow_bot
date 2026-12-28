from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout, wrap_untrusted_content

MAX_PAGE_CHARS = 6000
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 1_500_000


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


def web_search(query: str, *, max_results: int = 5, timeout: int = 10) -> list[dict[str, str]]:
    """Search the web using DuckDuckGo (zero API key) with timeout guard."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty")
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


def fetch_webpage(
    url: str,
    *,
    client: httpx.Client | None = None,
    max_chars: int = MAX_PAGE_CHARS,
    timeout: httpx.Timeout | float | None = None,
) -> str:
    """Fetch and extract readable text from an HTML or plain-text webpage safely."""
    current_url = url.strip()
    owns_client = client is None
    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    active_client = client or httpx.Client(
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
        if owns_client:
            active_client.close()


def _handle_web_search(_ctx: ToolContext, args: dict) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(ok=False, output="Missing required parameter 'query'.")
    max_results = int(args.get("max_results") or 5)
    try:
        hits = web_search(query, max_results=max_results)
    except Exception as exc:
        return ToolResult(ok=False, output=f"Web search timed out or failed: {exc}")
    if not hits:
        return ToolResult(ok=True, output=f"No search results found for '{query}'.")
    formatted = [
        f"{idx}. {h['title']}\n   URL: {h['url']}\n   {h['snippet']}"
        for idx, h in enumerate(hits, start=1)
    ]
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
            description="Search the web using DuckDuckGo for up-to-date facts, events, or links.",
            parameters={"query": "string (required)", "max_results": "int (optional, default 5)"},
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
