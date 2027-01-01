"""Lenient value coercion helpers for LLM-provided tool arguments."""

from __future__ import annotations

from typing import Any

_TRUE_STRINGS = {"1", "true", "yes", "on", "y"}
_FALSE_STRINGS = {"0", "false", "no", "off", "n"}


def parse_bool(value: Any, default: bool = False) -> bool:
    """Parse booleans the LLM may emit as JSON booleans, numbers, or strings.

    ``bool("false")`` is ``True`` in Python, so tool handlers must use this helper
    instead of a naive ``bool(args.get(...))``.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return default
        if cleaned in _TRUE_STRINGS:
            return True
        if cleaned in _FALSE_STRINGS:
            return False
    return default
