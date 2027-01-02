from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from juli.memory import CURRENT_SCHEMA_VERSION, ConversationMemory


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.memory = ConversationMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_wal_mode_and_schema_version(self) -> None:
        self.assertEqual(self.memory.get_journal_mode().lower(), "wal")
        self.assertEqual(self.memory.get_schema_version(), CURRENT_SCHEMA_VERSION)
        self.assertGreater(self.memory.get_db_size_bytes(), 0)

    def test_migration_from_v1_adds_monitoring_and_queued_alerts(self) -> None:
        v1_path = Path(self.tmpdir.name) / "v1.db"
        conn = sqlite3.connect(v1_path)
        conn.executescript(
            """
            CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')));
            CREATE TABLE subscribers (chat_id INTEGER PRIMARY KEY, city TEXT NOT NULL DEFAULT 'New Delhi', timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata', enabled INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL DEFAULT (datetime('now')));
            CREATE TABLE analysis_state (chat_id INTEGER PRIMARY KEY, last_analyzed_msg_id INTEGER NOT NULL DEFAULT 0, last_analyzed_at TEXT);
            CREATE TABLE notes (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')));
            CREATE TABLE todos (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, task TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT (datetime('now')), completed_at TEXT);
            CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')), UNIQUE(chat_id, key));
            CREATE TABLE reminders (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, kind TEXT NOT NULL DEFAULT 'plain', message TEXT NOT NULL, schedule_type TEXT NOT NULL, schedule_value TEXT NOT NULL, timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata', next_run_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, last_run_at TEXT, created_at TEXT NOT NULL DEFAULT (datetime('now')));
            CREATE TABLE interests (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, category TEXT NOT NULL DEFAULT 'interest', name TEXT NOT NULL, query TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '', active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')), UNIQUE(chat_id, category, name));
            CREATE TABLE personality_traits (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, trait TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')), UNIQUE(chat_id, trait));
            CREATE TABLE seen_alerts (chat_id INTEGER NOT NULL, item_hash TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL DEFAULT '', seen_at TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY (chat_id, item_hash));
            CREATE TABLE pending_actions (token TEXT PRIMARY KEY, chat_id INTEGER NOT NULL, tool_name TEXT NOT NULL, args_json TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', expires_at TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')));
            INSERT INTO subscribers (chat_id, city, timezone, enabled) VALUES (9, 'Pune', 'Asia/Kolkata', 1);
            PRAGMA user_version = 1;
            """
        )
        conn.close()

        migrated = ConversationMemory(db_path=v1_path)
        self.assertEqual(migrated.get_schema_version(), CURRENT_SCHEMA_VERSION)
        sub = migrated.get_subscriber(9)
        self.assertIsNotNone(sub)
        self.assertTrue(sub["monitoring_enabled"])
        migrated.queue_alerts(9, [{"category": "topic", "interest": "AI", "title": "Hello"}])
        self.assertEqual(len(migrated.pop_queued_alerts(9)), 1)

    def test_online_backup_and_retention(self) -> None:
        self.memory.upsert_fact(1, "city", "Pune")
        backup_dir = Path(self.tmpdir.name) / "backups"
        # Create two snapshots with explicit filenames to verify pruning reliably.
        (backup_dir).mkdir(parents=True, exist_ok=True)
        for old_name in ("test_20260101_000001.db", "test_20260101_000002.db"):
            (backup_dir / old_name).write_bytes(b"old")

        snap = self.memory.backup_database(backup_dir=backup_dir, keep=2)
        self.assertTrue(snap.exists())
        self.assertEqual(len(list(backup_dir.glob("test_*.db"))), 2)

        restored = ConversationMemory(db_path=snap)
        self.assertEqual(restored.list_facts(1)[0]["value"], "Pune")

    def test_clear_history_keeps_facts_and_interests(self) -> None:
        self.memory.add_message(1, "user", "Hi")
        self.memory.upsert_fact(1, "pet", "Bruno the dog")
        self.memory.upsert_interest(1, "topic", "SpaceX", query="SpaceX launches")

        deleted = self.memory.clear_history(1)
        self.assertEqual(deleted, 1)
        self.assertEqual(self.memory.get_history(1), [])
        self.assertEqual(self.memory.list_facts(1)[0]["value"], "Bruno the dog")
        self.assertEqual(self.memory.list_interests(1)[0]["name"], "SpaceX")

    def test_get_history_excludes_proactive_message_kinds(self) -> None:
        self.memory.add_message(3, "user", "hello there")
        self.memory.add_message(3, "assistant", "Good morning! Sunny in Pune.", message_kind="greeting:morning")
        self.memory.add_message(3, "assistant", "Fresh updates spotted", message_kind="alert")
        self.memory.add_message(3, "assistant", "Time for your standup!", message_kind="reminder")
        self.memory.add_message(3, "assistant", "Here's what I found.")

        history = self.memory.get_history(3)
        self.assertEqual(
            [(m["role"], m["content"]) for m in history],
            [("user", "hello there"), ("assistant", "Here's what I found.")],
        )

    def test_get_unanalyzed_messages_returns_only_user_rows(self) -> None:
        self.memory.add_message(4, "user", "I love chess")
        self.memory.add_message(4, "assistant", "Fresh chess tournament news!", message_kind="alert")
        self.memory.add_message(4, "assistant", "Good morning! Chess day today.", message_kind="greeting:morning")

        rows = self.memory.get_unanalyzed_messages(4)
        self.assertEqual([r["role"] for r in rows], ["user"])
        self.assertIn("chess", rows[0]["content"])

    def test_privacy_reset_marks_existing_history_analyzed(self) -> None:
        self.memory.add_message(8, "user", "I follow F1 racing closely")
        self.memory.upsert_interest(8, "topic", "F1")
        self.memory.upsert_personality_trait(8, "motorsport fan", "talks about F1 often")

        counts = self.memory.reset_inferred_profile(8)
        self.assertEqual(counts["interests"], 1)
        self.assertEqual(counts["personality_traits"], 1)
        self.assertEqual(self.memory.list_interests(8), [])
        # Old transcript must NOT be re-analyzed after the reset.
        self.assertEqual(self.memory.get_unanalyzed_messages(8), [])

        # Messages arriving after the reset still get analyzed.
        self.memory.add_message(8, "user", "Actually now I love baking sourdough")
        rows = self.memory.get_unanalyzed_messages(8)
        self.assertEqual(len(rows), 1)
        self.assertIn("sourdough", rows[0]["content"])

    def test_privacy_controls_export_and_queued_alerts(self) -> None:
        self.memory.upsert_subscriber(7, city="Mumbai")
        self.memory.upsert_fact(7, "name", "Sam")
        self.memory.add_note(7, "Idea", "Build Juli")
        self.memory.upsert_interest(7, "topic", "Cricket")
        self.memory.upsert_personality_trait(7, "friendly", "uses emojis")
        self.memory.mark_alert_seen(7, "abc", "Match result")
        self.memory.queue_alerts(7, [{"category": "topic", "interest": "Cricket", "title": "Update"}])

        exported = self.memory.export_chat_data(7)
        self.assertEqual(exported["facts"][0]["value"], "Sam")
        self.assertEqual(exported["notes"][0]["title"], "Idea")
        self.assertEqual(exported["interests"][0]["name"], "Cricket")

        self.memory.set_monitoring_enabled(7, False)
        self.assertFalse(self.memory.is_monitoring_enabled(7))

        counts = self.memory.reset_inferred_profile(7)
        self.assertEqual(counts["interests"], 1)
        self.assertEqual(counts["personality_traits"], 1)
        self.assertEqual(counts["seen_alerts"], 1)
        self.assertEqual(counts["queued_alerts"], 1)
        # Explicit facts & notes survive inferred profile reset.
        self.assertEqual(len(self.memory.list_facts(7)), 1)
        self.assertEqual(len(self.memory.list_notes(7)), 1)

    def test_notes_todos_reminders_and_pending_replay_protection(self) -> None:
        note_id = self.memory.add_note(5, "Groceries", "Milk, bread")
        self.assertEqual(len(self.memory.list_notes(5)), 1)
        self.assertTrue(self.memory.delete_note(5, note_id))

        todo_id = self.memory.add_todo(5, "Call dentist")
        self.assertTrue(self.memory.complete_todo(5, todo_id))
        self.assertEqual(self.memory.list_todos(5, include_done=False), [])

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        rem_id = self.memory.add_reminder(5, "Stand up", "once", now_iso, now_iso, kind="plain")
        due = self.memory.get_due_reminders(now_iso)
        self.assertEqual([r["id"] for r in due], [rem_id])
        self.memory.update_reminder_run(rem_id, next_run_at=None, active=False)
        self.assertEqual(self.memory.get_due_reminders(now_iso), [])

        pending = self.memory.create_pending_action(5, "delete_note", {"note_id": 1}, "Delete note #1?")
        self.assertTrue(self.memory.resolve_pending_action(pending["token"], "confirmed"))
        # Replay attempt must fail.
        self.assertFalse(self.memory.resolve_pending_action(pending["token"], "confirmed"))

    def test_search_messages_and_search_history_tool(self) -> None:
        from datetime import datetime, timezone

        from juli.config import BotConfig
        from juli.tools.registry import ToolContext, build_default_registry

        self.memory.add_message(99, "user", "My RRB NTPC exam date is Dec 28")
        self.memory.add_message(99, "assistant", "Got it, good luck for Dec 28!")
        self.memory.add_message(99, "user", "Discount is 50% off today")
        self.memory.add_message(100, "user", "Other chat RRB NTPC secret")

        hits = self.memory.search_messages(99, "RRB NTPC")
        self.assertEqual(len(hits), 1)
        self.assertIn("Dec 28", hits[0]["content"])

        # Wildcard characters are escaped and matched literally
        pct_hits = self.memory.search_messages(99, "50%")
        self.assertEqual(len(pct_hits), 1)
        self.assertIn("50%", pct_hits[0]["content"])

        cfg = BotConfig(
            bot_token="t",
            ai_api_key="k",
            ai_base_url="https://api.kitani.ai/v1",
            ai_model="m",
            system_prompt="s",
            default_city="Pune",
            default_timezone="Asia/Kolkata",
            history_limit=20,
            schedule={"morning": "08:00"},
        )
        registry = build_default_registry(cfg)
        ctx = ToolContext(
            chat_id=99,
            memory=self.memory,
            config=cfg,
            timezone="Asia/Kolkata",
            city="Pune",
            now=datetime.now(timezone.utc),
            is_allowed=True,
        )
        res = registry.execute("search_history", {"query": "NTPC"}, ctx)
        self.assertTrue(res.ok)
        self.assertIn("Dec 28", res.output)
        self.assertNotIn("Other chat", res.output)

        empty_res = registry.execute("search_history", {}, ctx)
        self.assertFalse(empty_res.ok)

    def test_save_fact_city_syncs_subscriber_city(self) -> None:
        from juli.config import BotConfig
        from juli.tools.registry import ToolContext, build_default_registry

        self.memory.upsert_subscriber(101, city="New Delhi", timezone="Asia/Kolkata")
        cfg = BotConfig(
            bot_token="t",
            ai_api_key="k",
            ai_base_url="https://api.kitani.ai/v1",
            ai_model="m",
            system_prompt="s",
            default_city="New Delhi",
            default_timezone="Asia/Kolkata",
            history_limit=20,
            schedule={"morning": "08:00"},
        )
        registry = build_default_registry(cfg)
        ctx = ToolContext(
            chat_id=101,
            memory=self.memory,
            config=cfg,
            timezone="Asia/Kolkata",
            city="New Delhi",
            now=datetime.now(timezone.utc),
            is_allowed=True,
        )
        res = registry.execute("save_fact", {"key": "City", "value": "Khardi, Maharashtra, India"}, ctx)
        self.assertTrue(res.ok)
        self.assertIn("Khardi, Maharashtra, India", res.output)
        self.assertEqual(self.memory.get_subscriber(101)["city"], "Khardi, Maharashtra, India")


if __name__ == "__main__":
    unittest.main()
