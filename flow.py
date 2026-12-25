from __future__ import annotations

import logging
from typing import Callable

from pocketflow import Flow, Node

from llm import generate_reply
from memory import ConversationMemory
from weather import fetch_weather

logger = logging.getLogger(__name__)

LLMCallable = Callable[[list[dict[str, str]]], str]
WeatherCallable = Callable[[str], str]

PERIOD_GREETING_FALLBACKS: dict[str, str] = {
    "morning": "Good morning! ☀️ Hope you have a bright and wonderful day ahead!",
    "afternoon": "Good afternoon! 🌤️ Hope your day is going smoothly!",
    "evening": "Good evening! 🌆 Hope you had a great day and get to relax!",
    "night": "Good night! 🌙 Wishing you a peaceful and restful sleep!",
}


class LoadHistoryNode(Node):
    """Loads recent conversation history for the chat and appends the new user message."""

    def prep(self, shared: dict) -> tuple[ConversationMemory, int, int, str]:
        return (
            shared["memory"],
            shared["chat_id"],
            shared.get("history_limit", 20),
            shared["user_message"],
        )

    def exec(self, inputs: tuple[ConversationMemory, int, int, str]) -> list[dict[str, str]]:
        memory, chat_id, history_limit, user_message = inputs
        history = memory.get_history(chat_id, limit=history_limit)
        return [*history, {"role": "user", "content": user_message}]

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
    """Generates Juli's warm greeting for the given time of day including weather data."""

    def prep(self, shared: dict) -> tuple[LLMCallable, str, str]:
        llm_fn = shared.get("llm_fn") or generate_reply
        return llm_fn, shared["period"], shared["weather_info"]

    def exec(self, inputs: tuple[LLMCallable, str, str]) -> str:
        llm_fn, period, weather_info = inputs
        prompt = (
            f"Send a warm, short {period} greeting as Juli to your user on Telegram. "
            f"Naturally include this live weather update in your message:\n{weather_info}\n"
            f"Keep it friendly and concise (2-4 sentences)."
        )
        try:
            return llm_fn([{"role": "user", "content": prompt}])
        except Exception:
            logger.exception("LLM greeting generation failed; using fallback for period=%s", period)
            fallback = PERIOD_GREETING_FALLBACKS.get(period, "Hello! Hope you're doing great!")
            return f"{fallback}\n\n{weather_info}"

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
    llm_fn: LLMCallable | None = None,
) -> str:
    """Run Juli's chat PocketFlow pipeline and return the generated reply."""
    shared: dict = {
        "chat_id": chat_id,
        "user_message": user_message,
        "memory": memory,
        "history_limit": history_limit,
        "llm_fn": llm_fn,
    }
    flow = build_chat_flow()
    flow.run(shared)
    return shared["reply"]


def run_greeting_flow(
    period: str,
    city: str,
    *,
    llm_fn: LLMCallable | None = None,
    weather_fn: WeatherCallable | None = None,
) -> str:
    """Run Juli's greeting + weather PocketFlow pipeline and return the message."""
    shared: dict = {
        "period": period,
        "city": city,
        "llm_fn": llm_fn,
        "weather_fn": weather_fn,
    }
    flow = build_greeting_flow()
    flow.run(shared)
    return shared["greeting"]