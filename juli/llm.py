from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, Sequence

from openai import OpenAI, RateLimitError

from juli.config import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT
from juli.stats import BotStats
from juli.tools.security import redact_secrets

logger = logging.getLogger(__name__)

# Concurrency budgets (O1.1): interactive turns and background jobs get separate
# semaphores so scheduler/monitor/analysis work can never starve a user reply.
_INTERACTIVE_SEMAPHORE = threading.BoundedSemaphore(2)
_BACKGROUND_SEMAPHORE = threading.BoundedSemaphore(1)


def configure_concurrency(interactive: int = 2, background: int = 1) -> None:
    """Resize the LLM call budgets (called once from run.py using BotConfig)."""
    global _INTERACTIVE_SEMAPHORE, _BACKGROUND_SEMAPHORE
    _INTERACTIVE_SEMAPHORE = threading.BoundedSemaphore(max(1, interactive))
    _BACKGROUND_SEMAPHORE = threading.BoundedSemaphore(max(1, background))


def _semaphore_for(background: bool):
    return _BACKGROUND_SEMAPHORE if background else _INTERACTIVE_SEMAPHORE


def _usage_int(response: object, field: str) -> int:
    """Best-effort extraction of a usage token count from an OpenAI-compatible response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0
    value = getattr(usage, field, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(field)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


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
    background: bool = False,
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

    semaphore = _semaphore_for(background)
    semaphore.acquire()
    try:
        return _generate_reply_locked(
            active_client=active_client,
            full_messages=full_messages,
            candidate_models=candidate_models,
            stats=stats,
            max_retries_per_model=max_retries_per_model,
            retry_delay_seconds=retry_delay_seconds,
            sleep_fn=sleep_fn,
            secret_hints=secret_hints,
        )
    finally:
        semaphore.release()


def _generate_reply_locked(
    *,
    active_client: OpenAI,
    full_messages: list[dict[str, str]],
    candidate_models: tuple[str, ...],
    stats: BotStats | None,
    max_retries_per_model: int,
    retry_delay_seconds: float,
    sleep_fn: Callable[[float], None],
    secret_hints: tuple[str, ...],
) -> str:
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
                    stats.record_llm_call(
                        fallback_used=fallback_used,
                        model=candidate,
                        prompt_tokens=_usage_int(response, "prompt_tokens"),
                        completion_tokens=_usage_int(response, "completion_tokens"),
                    )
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
