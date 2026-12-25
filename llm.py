from __future__ import annotations

import os
from openai import OpenAI

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
DEFAULT_SYSTEM_PROMPT = (
    "You are Juli, a warm, caring, and friendly AI assistant on Telegram. "
    "You greet the user in the morning, afternoon, evening, and night, "
    "and share helpful weather updates during greetings. "
    "Keep replies clear, warm, and concise unless the user asks for detail."
)


def create_client(
    api_key: str | None = None,
    base_url: str | None = None,
) -> OpenAI:
    key = api_key or os.getenv("AI_API_KEY")
    if not key:
        raise ValueError("AI_API_KEY environment variable is not set")
    url = base_url or os.getenv("AI_BASE_URL") or DEFAULT_BASE_URL
    return OpenAI(api_key=key, base_url=url)


def generate_reply(
    messages: list[dict[str, str]],
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Send conversation messages to the OpenAI-compatible AI/ML API endpoint."""
    active_client = client or create_client()
    active_model = model or os.getenv("AI_MODEL") or DEFAULT_MODEL
    active_prompt = system_prompt or os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT

    full_messages = [{"role": "system", "content": active_prompt}, *messages]
    response = active_client.chat.completions.create(
        model=active_model,
        messages=full_messages,
    )

    content = response.choices[0].message.content if response.choices else None
    if not content or not content.strip():
        raise ValueError("LLM returned an empty response")
    return content.strip()
