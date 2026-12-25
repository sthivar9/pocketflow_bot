from __future__ import annotations

from typing import Callable

from pocketflow import Flow, Node

from llm import generate_reply
from memory import ConversationMemory

LLMCallable = Callable[[list[dict[str, str]]], str]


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


def build_chat_flow() -> Flow:
    """Build the PocketFlow graph: LoadHistoryNode >> CallLLMNode >> SaveReplyNode."""
    load_history = LoadHistoryNode()
    call_llm = CallLLMNode()
    save_reply = SaveReplyNode()
    load_history >> call_llm >> save_reply
    return Flow(start=load_history)


def run_chat_flow(
    chat_id: int,
    user_message: str,
    memory: ConversationMemory,
    *,
    history_limit: int = 20,
    llm_fn: LLMCallable | None = None,
) -> str:
    """Run the assistant PocketFlow pipeline and return the generated reply."""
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