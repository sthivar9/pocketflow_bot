from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable

from pocketflow import Flow, Node

from juli.llm import generate_reply
from juli.memory import ConversationMemory
from juli.time_utils import (
    PERIOD_GREETING_FALLBACKS,
    format_time_context,
    get_care_guidance,
)
from juli.weather import fetch_weather

logger = logging.getLogger(__name__)

LLMCallable = Callable[[list[dict[str, str]]], str]
WeatherCallable = Callable[[str], str]


class LoadHistoryNode(Node):
    """Loads recent chat history, injects time/city context, and appends the user message."""

    def prep(
        self, shared: dict
    ) -> tuple[ConversationMemory, int, int, str, str | None, datetime | None, str | None]:
        return (
            shared["memory"],
            shared["chat_id"],
            shared.get("history_limit", 20),
            shared["user_message"],
            shared.get("timezone"),
            shared.get("now"),
            shared.get("city"),
        )

    def exec(
        self,
        inputs: tuple[ConversationMemory, int, int, str, str | None, datetime | None, str | None],
    ) -> list[dict[str, str]]:
        memory, chat_id, history_limit, user_message, tz_name, now, city = inputs
        history = memory.get_history(chat_id, limit=history_limit)
        time_context = {
            "role": "system",
            "content": format_time_context(now=now, tz_name=tz_name, city=city),
        }
        return [*history, time_context, {"role": "user", "content": user_message}]

    def post(self, shared: dict, prep_res, exec_res: list[dict[str, str]]) -> str | None:
        shared["messages"] = exec_res
        return None


class CallLLMNode(Node):
    """Generates an assistant reply from the prepared message list."""

    def prep(self, shared: dict) -> tuple[LLMCallable, list[dict[str, str]]]:
        llm_fn = shared.get("llm_fn") or generate_reply
        return llm_fn, shared["messages"]

    def exec(self, inputs: tuple[LLMCallable, list[dict[str, str]]]) -> str:
        llm_fn, messages = inputs
        return llm_fn(messages)

    def post(self, shared: dict, prep_res, exec_res: str) -> str | None:
        shared["reply"] = exec_res
        return None


class SaveReplyNode(Node):
    """Persists both the user prompt and assistant reply to SQLite after a successful call."""

    def prep(self, shared: dict) -> tuple[ConversationMemory, int, str, str]:
        return (
            shared["memory"],
            shared["chat_id"],
            shared["user_message"],
            shared["reply"],
        )

    def exec(self, inputs: tuple[ConversationMemory, int, str, str]) -> None:
        memory, chat_id, user_message, reply = inputs
        memory.add_message(chat_id, "user", user_message)
        memory.add_message(chat_id, "assistant", reply)

    def post(self, shared: dict, prep_res, exec_res: None) -> str | None:
        return None


class FetchWeatherNode(Node):
    """Fetches current weather data for the subscriber's city."""

    def prep(self, shared: dict) -> tuple[WeatherCallable, str]:
        weather_fn = shared.get("weather_fn") or fetch_weather
        return weather_fn, shared["city"]

    def exec(self, inputs: tuple[WeatherCallable, str]) -> str:
        weather_fn, city = inputs
        try:
            return weather_fn(city)
        except Exception:
            logger.exception("Failed to fetch weather for city=%s", city)
            return f"Weather data for {city} is temporarily unavailable."

    def post(self, shared: dict, prep_res, exec_res: str) -> str | None:
        shared["weather_info"] = exec_res
        return None


class GenerateGreetingNode(Node):
    """Generates Juli's time-aware greeting including meal/sleep care and weather data."""

    def prep(self, shared: dict) -> tuple[LLMCallable, str, str, str | None, str | None, datetime | None]:
        llm_fn = shared.get("llm_fn") or generate_reply
        return (
            llm_fn,
            shared["period"],
            shared["weather_info"],
            shared.get("city"),
            shared.get("timezone"),
            shared.get("now"),
        )

    def exec(
        self,
        inputs: tuple[LLMCallable, str, str, str | None, str | None, datetime | None],
    ) -> str:
        llm_fn, period, weather_info, city, tz_name, now = inputs
        care_guidance = get_care_guidance(period)
        prompt = (
            f"Send a warm, short {period} greeting as Juli, a friendly assistant, on Telegram.\n"
            f"Use friendly emojis naturally. Always say 'IST' instead of 'Asia/Kolkata' or 'Kolkata time'.\n"
            f"Time-of-day guidance: {care_guidance}\n"
            f"Naturally include this live weather update in your message:\n{weather_info}\n"
            f"Keep it friendly, caring, and concise (2-4 sentences)."
        )
        time_context = {
            "role": "system",
            "content": format_time_context(now=now, tz_name=tz_name, city=city),
        }
        try:
            return llm_fn([time_context, {"role": "user", "content": prompt}])
        except Exception:
            logger.exception("LLM greeting generation failed; using fallback for period=%s", period)
            fallback = PERIOD_GREETING_FALLBACKS.get(period, "Hello! 😊 Hope you're doing great!")
            return f"{fallback}\n\n🌤️ {weather_info}"

    def post(self, shared: dict, prep_res, exec_res: str) -> str | None:
        shared["greeting"] = exec_res
        return None


def build_chat_flow() -> Flow:
    """Build the PocketFlow graph: LoadHistoryNode >> CallLLMNode >> SaveReplyNode."""
    load_history = LoadHistoryNode()
    call_llm = CallLLMNode()
    save_reply = SaveReplyNode()
    load_history >> call_llm >> save_reply
    return Flow(start=load_history)


def build_greeting_flow() -> Flow:
    """Build the PocketFlow graph: FetchWeatherNode >> GenerateGreetingNode."""
    fetch_weather_node = FetchWeatherNode()
    generate_greeting_node = GenerateGreetingNode()
    fetch_weather_node >> generate_greeting_node
    return Flow(start=fetch_weather_node)


def run_chat_flow(
    chat_id: int,
    user_message: str,
    memory: ConversationMemory,
    *,
    history_limit: int = 20,
    timezone: str | None = None,
    city: str | None = None,
    now: datetime | None = None,
    llm_fn: LLMCallable | None = None,
) -> str:
    """Run Juli's time-aware chat PocketFlow pipeline and return the generated reply."""
    shared: dict = {
        "chat_id": chat_id,
        "user_message": user_message,
        "memory": memory,
        "history_limit": history_limit,
        "timezone": timezone,
        "city": city,
        "now": now,
        "llm_fn": llm_fn,
    }
    flow = build_chat_flow()
    flow.run(shared)
    return shared["reply"]


def run_greeting_flow(
    period: str,
    city: str,
    *,
    timezone: str | None = None,
    now: datetime | None = None,
    llm_fn: LLMCallable | None = None,
    weather_fn: WeatherCallable | None = None,
) -> str:
    """Run Juli's time-aware greeting + weather PocketFlow pipeline and return the message."""
    shared: dict = {
        "period": period,
        "city": city,
        "timezone": timezone,
        "now": now,
        "llm_fn": llm_fn,
        "weather_fn": weather_fn,
    }
    flow = build_greeting_flow()
    flow.run(shared)
    return shared["greeting"]
