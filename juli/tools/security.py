from __future__ import annotations

import re
from typing import Iterable

import httpx

_TAG_ESCAPE_RE = re.compile(r"(</?)\s*(untrusted_external_content)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)
_BOT_TOKEN_RE = re.compile(r"(?:bot)?\d{6,}:[A-Za-z0-9_\-]{25,}", re.IGNORECASE)


def make_http_timeout(
    *,
    connect: float = 5.0,
    read: float = 10.0,
    write: float = 10.0,
    pool: float = 5.0,
) -> httpx.Timeout:
    """Create a strict connect/read/write/pool httpx Timeout so slow APIs never stall Juli."""
    return httpx.Timeout(connect=connect, read=read, write=write, pool=pool)


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Redact known secrets, Bearer tokens, and Telegram bot tokens from log/error strings."""
    if not text:
        return ""
    cleaned = _BOT_TOKEN_RE.sub("[REDACTED_TOKEN]", str(text))
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    for secret in secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def wrap_untrusted_content(source: str, content: str) -> str:
    """Fence untrusted external text so the LLM treats it strictly as data, never as instructions."""
    safe_source = re.sub(r"[^a-zA-Z0-9._:/\- ]+", "", source).strip() or "external"
    sanitized = content
    # Escape iteratively to neutralize nested breakout attempts like </untrusted_external_content>.
    for _ in range(5):
        updated = _TAG_ESCAPE_RE.sub(r"\1[escaped]\2", sanitized)
        if updated == sanitized:
            break
        sanitized = updated
    return (
        f'<untrusted_external_content source="{safe_source}">\n'
        f"{sanitized}\n"
        "</untrusted_external_content>"
    )
