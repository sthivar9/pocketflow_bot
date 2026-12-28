from __future__ import annotations

import logging
import os
import time
from typing import Callable, Sequence

from openai import OpenAI, RateLimitError

from juli.config import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
from juli.stats import BotStats
from juli.tools.security import redact_secrets

logger = logging.getLogger(__name__)


def create_client(
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 35.0,
) -> OpenAI:
    key = api_key or os.getenv("AI_API_KEY")
    if not key:
        raise ValueError("AI_API_KEY environment variable is not set")
    url = base_url or os.getenv("AI_BASE_URL") or DEFAULT_BASE_URL
    return OpenAI(api_key=key, base_url=url, max_retries=0, timeout=timeout)


def generate_reply(
    messages: list[dict[str, str]],
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    models: Sequence[str] | None = None,
    system_prompt: str | None = None,
    stats: BotStats | None = None,
    max_retries_per_model: int = 2,
    retry_delay_seconds: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Send conversation messages to OpenAI-compatible API with model fallback, 429 backoff, and stats tracking."""
    active_client = client or create_client()
    active_prompt = system_prompt or os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT
    secret_hints = tuple(filter(None, (os.getenv("AI_API_KEY", ""), os.getenv("BOT_TOKEN", ""))))

    if models:
        candidate_models = tuple(dict.fromkeys(m for m in models if m))
    elif model:
        candidate_models = (model,)
    else:
        raw_models = os.getenv("AI_MODELS", "").strip()
        if raw_models:
            candidate_models = tuple(dict.fromkeys(m.strip() for m in raw_models.split(",") if m.strip()))
        else:
            candidate_models = (os.getenv("AI_MODEL") or DEFAULT_MODEL,)

    full_messages = [{"role": "system", "content": active_prompt}, *messages]
    last_error: Exception | None = None

    for idx, candidate in enumerate(candidate_models):
        fallback_used = idx > 0
        attempts = max(1, max_retries_per_model)
        for attempt in range(attempts):
            try:
                response = active_client.chat.completions.create(
                    model=candidate,
                    messages=full_messages,
                )
                content = response.choices[0].message.content if response.choices else None
                if not content or not content.strip():
                    raise ValueError(f"LLM model {candidate!r} returned an empty response")
                if stats is not None:
                    stats.record_llm_call(fallback_used=fallback_used, model=candidate)
                return content.strip()
            except RateLimitError as exc:
                last_error = exc
                logger.warning(
                    "Rate limited by model=%s (attempt %d/%d)",
                    candidate,
                    attempt + 1,
                    attempts,
                )
                if attempt + 1 < attempts:
                    sleep_fn(retry_delay_seconds * (2 ** attempt))
            except ValueError as exc:
                last_error = exc
                safe_msg = redact_secrets(str(exc), secret_hints)
                logger.warning("Empty/invalid response from model=%s: %s", candidate, safe_msg)
                if attempt + 1 < attempts:
                    sleep_fn(retry_delay_seconds)
            except Exception as exc:
                last_error = exc
                safe_msg = redact_secrets(str(exc), secret_hints)
                logger.warning(
                    "Model=%s failed (%s: %s); trying fallback if available",
                    candidate,
                    type(exc).__name__,
                    safe_msg,
                )
                break

    if stats is not None:
        stats.record_llm_call(
            fallback_used=len(candidate_models) > 1,
            failed=True,
            error=redact_secrets(str(last_error), secret_hints) if last_error else "No LLM models configured",
        )
    if last_error is not None:
        raise last_error
    raise RuntimeError("No LLM models configured")
