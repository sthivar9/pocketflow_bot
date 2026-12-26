from __future__ import annotations

import re

import httpx

_TAG_ESCAPE_RE = re.compile(r"(</?)\s*(untrusted_external_content)", re.IGNORECASE)


def make_http_timeout(
    *,
    connect: float = 5.0,
    read: float = 10.0,
    write: float = 10.0,
    pool: float = 5.0,
) -> httpx.Timeout:
    """Create a strict connect/read/write/pool httpx Timeout so slow APIs never stall Juli."""
    return httpx.Timeout(connect=connect, read=read, write=write, pool=pool)


def wrap_untrusted_content(source: str, content: str) -> str:
    """Fence untrusted external text so the LLM treats it strictly as data, never as instructions."""
    safe_source = re.sub(r'[^a-zA-Z0-9._:/\- ]+', "", source).strip() or "external"
    sanitized = _TAG_ESCAPE_RE.sub(r"\1[escaped]\2", content)
    return (
        f'<untrusted_external_content source="{safe_source}">\n'
        f"{sanitized}\n"
        "</untrusted_external_content>"
    )
