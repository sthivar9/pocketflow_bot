from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flow import run_chat_flow
from llm import generate_reply
from memory import ConversationMemory
from run import split_message


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_add_get_and_order(self) -> None:
        self.memory.add_message(1, "user", "Hello")
        self.memory.add_message(1, "assistant", "Hi there!")
        self.memory.add_message(1, "user", "How are you?")

        history = self.memory.get_history(1, limit=2)
        self.assertEqual(
            history,
            [
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
        )

    def test_chat_isolation_and_clear(self) -> None:
        self.memory.add_message(1, "user", "Chat 1 message")
        self.memory.add_message(2, "user", "Chat 2 message")

        deleted = self.memory.clear_history(1)
        self.assertEqual(deleted, 1)
        self.assertEqual(self.memory.get_history(1), [])
        self.assertEqual(
            self.memory.get_history(2),
            [{"role": "user", "content": "Chat 2 message"}],
        )

    def test_zero_limit_returns_empty(self) -> None:
        self.memory.add_message(1, "user", "Hi")
        self.assertEqual(self.memory.get_history(1, limit=0), [])


class ChatFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_flow_loads_history_calls_llm_and_saves_messages(self) -> None:
        self.memory.add_message(42, "user", "My name is Asha")
        self.memory.add_message(42, "assistant", "Nice to meet you, Asha!")

        captured: list[dict[str, str]] = []

        def fake_llm(messages: list[dict[str, str]]) -> str:
            captured.extend(messages)
            return "Your name is Asha!"

        reply = run_chat_flow(
            42,
            "What is my name?",
            self.memory,
            history_limit=10,
            llm_fn=fake_llm,
        )

        self.assertEqual(reply, "Your name is Asha!")
        self.assertEqual(
            captured,
            [
                {"role": "user", "content": "My name is Asha"},
                {"role": "assistant", "content": "Nice to meet you, Asha!"},
                {"role": "user", "content": "What is my name?"},
            ],
        )
        self.assertEqual(
            self.memory.get_history(42, limit=10),
            [
                {"role": "user", "content": "My name is Asha"},
                {"role": "assistant", "content": "Nice to meet you, Asha!"},
                {"role": "user", "content": "What is my name?"},
                {"role": "assistant", "content": "Your name is Asha!"},
            ],
        )

    def test_flow_does_not_persist_when_llm_fails(self) -> None:
        def failing_llm(_messages: list[dict[str, str]]) -> str:
            raise RuntimeError("API error")

        with self.assertRaises(RuntimeError):
            run_chat_flow(99, "Hello?", self.memory, llm_fn=failing_llm)

        self.assertEqual(self.memory.get_history(99), [])


class LLMClientTests(unittest.TestCase):
    def test_generate_reply_prepends_system_prompt(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  Hey!  "))]
        )

        reply = generate_reply(
            [{"role": "user", "content": "Hi"}],
            client=mock_client,
            model="test-model",
            system_prompt="Be friendly.",
        )

        self.assertEqual(reply, "Hey!")
        mock_client.chat.completions.create.assert_called_once_with(
            model="test-model",
            messages=[
                {"role": "system", "content": "Be friendly."},
                {"role": "user", "content": "Hi"},
            ],
        )

    def test_missing_api_key_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                generate_reply([{"role": "user", "content": "Hi"}])


class SplitMessageTests(unittest.TestCase):
    def test_short_message_unchanged(self) -> None:
        self.assertEqual(split_message("hello", max_length=10), ["hello"])

    def test_long_message_splits_on_boundary(self) -> None:
        text = "first line\nsecond line\nthird line"
        chunks = split_message(text, max_length=15)
        self.assertTrue(all(len(c) <= 15 for c in chunks))
        self.assertEqual(chunks, ["first line", "second line", "third line"])


if __name__ == "__main__":
    unittest.main()
