from __future__ import annotations

import html
import logging
import re
import threading
from dataclasses import dataclass
from urllib.parse import urlparse

from telegram.constants import ParseMode
from telegram.error import BadRequest

logger = logging.getLogger(__name__)

TELEGRAM_SAFE_CHUNK_SIZE = 3800


@dataclass(frozen=True)
class LayoutStyle:
    name: str
    divider: str
    bullet: str
    header_prefix: str
    use_quote_wrap: bool
    tone_instruction: str


LAYOUT_STYLES: tuple[LayoutStyle, ...] = (
    LayoutStyle(
        name="classic_card",
        divider="──────────",
        bullet="•",
        header_prefix="✨ ",
        use_quote_wrap=False,
        tone_instruction="Use a crisp bold title, a short divider feel, clean bullet points, and a warm short closing line.",
    ),
    LayoutStyle(
        name="editorial_quote",
        divider="┄┄┄┄┄┄┄┄┄┄",
        bullet="▸",
        header_prefix="📌 ",
        use_quote_wrap=True,
        tone_instruction="Start with a fresh, upbeat opening line, highlight the key takeaway in a short '> ' blockquote, then concise points.",
    ),
    LayoutStyle(
        name="compact_digest",
        divider="• • • • •",
        bullet="▫️",
        header_prefix="🌟 ",
        use_quote_wrap=False,
        tone_instruction="Keep the layout airy and scannable with emoji lead-ins, short crisp phrases, and no repeated greeting phrasing.",
    ),
    LayoutStyle(
        name="minimal_modern",
        divider="━━━━━━━━━━",
        bullet="–",
        header_prefix="💬 ",
        use_quote_wrap=True,
        tone_instruction="Use a natural conversational opener, minimal clutter, bold key terms only, and a relaxed friendly sign-off.",
    ),
)


class _StyleTracker:
    """Thread-safe tracker that prevents back-to-back messages from using the same layout."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_index: dict[tuple[int, str], int] = {}

    def next_style(self, chat_id: int, category: str = "default") -> LayoutStyle:
        key = (chat_id, category)
        with self._lock:
            prev = self._last_index.get(key)
            if prev is None:
                idx = abs(hash((chat_id, category))) % len(LAYOUT_STYLES)
            else:
                idx = (prev + 1) % len(LAYOUT_STYLES)
            self._last_index[key] = idx
        return LAYOUT_STYLES[idx]

    def reset(self) -> None:
        with self._lock:
            self._last_index.clear()


_tracker = _StyleTracker()


def pick_next_style(chat_id: int, category: str = "default") -> LayoutStyle:
    """Return the next layout style for (chat_id, category), never repeating the previous one."""
    return _tracker.next_style(chat_id, category)


def reset_style_tracker() -> None:
    _tracker.reset()


def format_variation_instruction(chat_id: int, category: str = "default") -> str:
    """Build a short style directive so consecutive replies/greetings look fresh and distinct."""
    style = pick_next_style(chat_id, category)
    return (
        f"Visual layout style for THIS message ('{style.name}'): {style.tone_instruction} "
        f"Use Telegram-friendly Markdown (**bold**, *italic*, `code`, > blockquote, bullet lines starting with '- '). "
        f"Vary your opener, emoji choices, and sentence rhythm so this does NOT look repeated or identical to previous messages. "
        f"Do NOT mention the style name."
    )


def format_card(
    title: str,
    sections: list[tuple[str, list[str]]],
    *,
    chat_id: int = 0,
    category: str = "card",
    footer: str = "",
    highlight: str = "",
) -> str:
    """Render a visually balanced, varied Markdown card that converts cleanly to Telegram HTML."""
    style = pick_next_style(chat_id, category)
    lines: list[str] = [f"{style.header_prefix}**{title.strip()}**"]

    if highlight.strip():
        if style.use_quote_wrap:
            lines.append(f"> {highlight.strip()}")
        else:
            lines.append(f"*{highlight.strip()}*")

    lines.append(style.divider)

    for heading, items in sections:
        clean_items = [item.strip() for item in items if item and item.strip()]
        if not clean_items:
            continue
        if heading.strip():
            lines.append(f"\n**{heading.strip()}**")
        for item in clean_items:
            lines.append(f"{style.bullet} {item}")

    if footer.strip():
        lines.append(f"\n_{footer.strip()}_")

    return "\n".join(lines).strip()


_CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"__(.+?)__")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<![A-Za-z0-9_])_([^\s_](?:[^_\n]*?[^\s_])?)_(?![A-Za-z0-9_])")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+", re.MULTILINE)
_HR_RE = re.compile(r"^\s*(?:---+|___+|\*\*\*+)\s*$", re.MULTILINE)


def _format_inline(escaped_line: str) -> str:
    """Convert inline Markdown tokens on an already HTML-escaped line into Telegram HTML."""
    # Links (safe http/https only).
    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        raw_url = html.unescape(match.group(2))
        parsed = urlparse(raw_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return label
        safe_url = html.escape(raw_url, quote=True)
        return f'<a href="{safe_url}">{label}</a>'

    line = _LINK_RE.sub(_replace_link, escaped_line)
    line = _BOLD_STAR_RE.sub(r"<b>\1</b>", line)
    line = _BOLD_UNDER_RE.sub(r"<b>\1</b>", line)
    line = _STRIKE_RE.sub(r"<s>\1</s>", line)
    line = _ITALIC_STAR_RE.sub(r"<i>\1</i>", line)
    line = _ITALIC_UNDER_RE.sub(r"<i>\1</i>", line)
    return line


def markdown_to_telegram_html(text: str) -> str:
    """Safely convert common Markdown to clean Telegram HTML without external fragile parsers."""
    if not text:
        return ""

    placeholders: dict[str, str] = {}

    def _store(rendered_html: str) -> str:
        token = f"\x00PH{len(placeholders)}\x00"
        placeholders[token] = rendered_html
        return token

    # 1. Preserve fenced code blocks.
    def _code_block(match: re.Match[str]) -> str:
        code = html.escape(match.group(1).strip("\n"), quote=False)
        return _store(f"<pre><code>{code}</code></pre>")

    working = _CODE_BLOCK_RE.sub(_code_block, text)

    # 2. Preserve inline code.
    def _inline_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1), quote=False)
        return _store(f"<code>{code}</code>")

    working = _INLINE_CODE_RE.sub(_inline_code, working)

    # 3. Structural normalizations before escaping.
    working = _HR_RE.sub("──────────", working)
    working = _BULLET_RE.sub(r"\1• ", working)

    # 4. Escape HTML globally, then process blockquotes, headings, and inline markup line-by-line.
    raw_lines = working.splitlines()
    out_lines: list[str] = []
    quote_buffer: list[str] = []

    def _flush_quote() -> None:
        if quote_buffer:
            inner = "\n".join(quote_buffer)
            out_lines.append(f"<blockquote>{inner}</blockquote>")
            quote_buffer.clear()

    for raw in raw_lines:
        stripped = raw.lstrip()
        if stripped.startswith("> ") or stripped == ">":
            content = stripped[2:] if stripped.startswith("> ") else ""
            escaped = html.escape(content, quote=False)
            quote_buffer.append(_format_inline(escaped))
            continue

        _flush_quote()
        heading_match = _HEADING_RE.match(raw)
        if heading_match:
            escaped = html.escape(heading_match.group(1), quote=False)
            out_lines.append(f"<b>{_format_inline(escaped)}</b>")
        else:
            escaped = html.escape(raw, quote=False)
            out_lines.append(_format_inline(escaped))

    _flush_quote()
    result = "\n".join(out_lines)
    # Collapse 3+ consecutive newlines into a clean single blank line.
    result = re.sub(r"\n{3,}", "\n\n", result).strip()

    # 5. Restore protected code blocks / inline code.
    for token, snippet in placeholders.items():
        result = result.replace(token, snippet)
    return result


def strip_markdown_plain(text: str) -> str:
    """Fallback plain-text cleaner if Telegram ever rejects HTML entities."""
    cleaned = _CODE_BLOCK_RE.sub(r"\1", text)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1 (\2)", cleaned)
    cleaned = _HEADING_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_STAR_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_UNDER_RE.sub(r"\1", cleaned)
    cleaned = _STRIKE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDER_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"^\s*>\s?", "", cleaned, flags=re.MULTILINE)
    cleaned = _BULLET_RE.sub(r"\1• ", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def split_raw_text(text: str, max_length: int = TELEGRAM_SAFE_CHUNK_SIZE) -> list[str]:
    """Split text BEFORE HTML conversion so HTML tags are never cut mid-tag."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_length:
        split_at = remaining.rfind("\n\n", 0, max_length)
        if split_at == -1:
            split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at == -1:
            split_at = max_length
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def send_formatted_reply(
    message,
    text: str,
    *,
    reply_markup=None,
    disable_web_page_preview: bool = True,
) -> None:
    """Reply with rich Telegram HTML, splitting safely and falling back to plain text on error."""
    chunks = split_raw_text(text)
    for idx, chunk in enumerate(chunks):
        markup = reply_markup if idx == len(chunks) - 1 else None
        rendered = markdown_to_telegram_html(chunk)
        try:
            await message.reply_text(
                rendered,
                parse_mode=ParseMode.HTML,
                reply_markup=markup,
                disable_web_page_preview=disable_web_page_preview,
            )
        except BadRequest as exc:
            logger.debug("HTML reply rejected (%s); falling back to plain text", exc)
            await message.reply_text(
                strip_markdown_plain(chunk),
                reply_markup=markup,
                disable_web_page_preview=disable_web_page_preview,
            )


async def send_formatted_to_chat(
    bot,
    chat_id: int,
    text: str,
    *,
    reply_markup=None,
    disable_web_page_preview: bool = True,
) -> list[int]:
    """Proactively send a rich Telegram HTML message to chat_id and return sent message IDs."""
    chunks = split_raw_text(text)
    message_ids: list[int] = []
    for idx, chunk in enumerate(chunks):
        markup = reply_markup if idx == len(chunks) - 1 else None
        rendered = markdown_to_telegram_html(chunk)
        try:
            sent = await bot.send_message(
                chat_id=chat_id,
                text=rendered,
                parse_mode=ParseMode.HTML,
                reply_markup=markup,
                disable_web_page_preview=disable_web_page_preview,
            )
        except BadRequest as exc:
            logger.debug("HTML send rejected (%s); falling back to plain text", exc)
            sent = await bot.send_message(
                chat_id=chat_id,
                text=strip_markdown_plain(chunk),
                reply_markup=markup,
                disable_web_page_preview=disable_web_page_preview,
            )
        msg_id = getattr(sent, "message_id", None)
        if isinstance(msg_id, int):
            message_ids.append(msg_id)
    return message_ids


async def edit_formatted_message(
    message,
    text: str,
    *,
    reply_markup=None,
    disable_web_page_preview: bool = True,
) -> None:
    """Edit an existing Telegram message using rich HTML with plain-text fallback."""
    rendered = markdown_to_telegram_html(text)
    try:
        await message.edit_text(
            rendered,
            parse_mode=ParseMode.HTML,
            reply_markup=reply_markup,
            disable_web_page_preview=disable_web_page_preview,
        )
    except BadRequest as exc:
        if "not modified" in str(exc).lower():
            return
        logger.debug("HTML edit rejected (%s); falling back to plain text", exc)
        try:
            await message.edit_text(
                strip_markdown_plain(text),
                reply_markup=reply_markup,
                disable_web_page_preview=disable_web_page_preview,
            )
        except BadRequest as inner_exc:
            if "not modified" not in str(inner_exc).lower():
                logger.warning("Plain edit failed: %s", inner_exc)
    except Exception:
        logger.warning("Failed to edit formatted message", exc_info=True)
