from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse
from xml.sax.saxutils import escape

import httpx

import run as bot_run
from juli.cloud_backup import (
    CloudBackupError,
    S3BackupClient,
    list_remote_snapshots,
    restore_latest_backup,
    upload_backup_bundle,
)
from juli.config import BotConfig
from juli.memory import ConversationMemory
from juli.scheduler import _run_database_backup
from juli.stats import BotStats


def _make_config(**overrides) -> BotConfig:
    defaults = dict(
        bot_token="test-bot-token",
        ai_api_key="test-ai-key",
        ai_base_url="https://api.kitani.ai/v1",
        ai_model="test-model",
        ai_models=("test-model",),
        system_prompt="You are Juli.",
        default_city="Pune",
        default_timezone="Asia/Kolkata",
        history_limit=20,
        schedule={"morning": "08:00", "afternoon": "13:00", "evening": "18:00", "night": "22:00"},
        backup_s3_endpoint="https://s3.eu-central-003.backblazeb2.com",
        backup_s3_region="eu-central-003",
        backup_bucket="juli-backups",
        backup_key_id="key-id-123",
        backup_app_key="super-secret-app-key-xyz",
        backup_prefix="juli/backups",
        backup_cloud_keep_count=2,
        backup_auto_restore=True,
        backup_on_shutdown=True,
        backup_encryption_key="",
    )
    defaults.update(overrides)
    return BotConfig(**defaults)


class _InMemoryS3:
    """Tiny in-memory S3 mock implementing PUT/GET/DELETE/ListObjectsV2 via httpx.MockTransport."""

    def __init__(self, bucket: str = "juli-backups") -> None:
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.fail_get_status: int | None = None
        self.fail_put_status: int | None = None

    def _extract_key(self, path: str) -> str:
        prefix = f"/{self.bucket}/"
        if path.startswith(prefix):
            return path[len(prefix) :]
        return ""

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path, dict(request.headers)))
        parsed = urlparse(str(request.url))
        key = self._extract_key(parsed.path)
        query = parse_qs(parsed.query)

        if request.method == "PUT":
            if self.fail_put_status is not None:
                return httpx.Response(
                    self.fail_put_status,
                    text="error with secret super-secret-app-key-xyz",
                    request=request,
                )
            self.objects[key] = request.content
            return httpx.Response(200, request=request)

        if request.method == "GET" and query.get("list-type") == ["2"]:
            pfx = query.get("prefix", [""])[0]
            rows = []
            for obj_key in sorted(self.objects):
                if obj_key.startswith(pfx):
                    rows.append(
                        f"<Contents><Key>{escape(obj_key)}</Key>"
                        f"<LastModified>2026-12-31T04:00:00Z</LastModified>"
                        f"<Size>{len(self.objects[obj_key])}</Size></Contents>"
                    )
            body = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                "<IsTruncated>false</IsTruncated>"
                + "".join(rows)
                + "</ListBucketResult>"
            )
            return httpx.Response(200, text=body, request=request)

        if request.method == "GET":
            if self.fail_get_status is not None:
                return httpx.Response(
                    self.fail_get_status,
                    text="access denied super-secret-app-key-xyz",
                    request=request,
                )
            if key not in self.objects:
                return httpx.Response(404, text="NoSuchKey", request=request)
            return httpx.Response(200, content=self.objects[key], request=request)

        if request.method == "DELETE":
            self.objects.pop(key, None)
            return httpx.Response(204, request=request)

        return httpx.Response(405, request=request)

    def make_client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def _create_persona_db(path: Path, name: str = "Aarav", day: str = "2026-12-30") -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS names (chat_id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS days (chat_id INTEGER, day TEXT, PRIMARY KEY (chat_id, day))")
        conn.execute("INSERT OR REPLACE INTO names (chat_id, name) VALUES (1, ?)", (name,))
        conn.execute("INSERT OR IGNORE INTO days (chat_id, day) VALUES (1, ?)", (day,))
        conn.commit()
    finally:
        conn.close()


def _read_persona_name(path: Path) -> str | None:
    conn = sqlite3.connect(path)
    try:
        row = conn.execute("SELECT name FROM names WHERE chat_id = 1").fetchone()
        return row[0] if row else None
    finally:
        conn.close()


class CloudBackupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.db_path = self.root / "conversations.db"
        self.persona_path = self.root / "juli_persona.db"
        self.state_dir = self.root / "backups"
        self.memory = ConversationMemory(db_path=self.db_path)
        self.memory.upsert_subscriber(1, city="Pune", timezone="Asia/Kolkata")
        self.memory.add_message(1, "user", "Remember my coffee order is black americano")
        _create_persona_db(self.persona_path, name="Aarav")
        self.s3 = _InMemoryS3()
        self.config = _make_config()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_sigv4_signing_and_region_inference(self) -> None:
        with patch.dict(
            os.environ,
            {
                "BOT_TOKEN": "tok",
                "AI_API_KEY": "key",
                "BACKUP_S3_ENDPOINT": "https://s3.eu-central-003.backblazeb2.com/",
                "BACKUP_BUCKET": "my-bucket",
                "BACKUP_KEY_ID": "kid",
                "BACKUP_APP_KEY": "secret",
            },
            clear=True,
        ):
            cfg = BotConfig.from_env()
        self.assertTrue(cfg.has_cloud_backup_config())
        self.assertEqual(cfg.backup_s3_region, "eu-central-003")
        self.assertEqual(cfg.backup_prefix, "juli/backups")

        with S3BackupClient(
            endpoint=self.config.backup_s3_endpoint,
            region=self.config.backup_s3_region,
            bucket=self.config.backup_bucket,
            access_key=self.config.backup_key_id,
            secret_key=self.config.backup_app_key,
            client=self.s3.make_client(),
        ) as client:
            client.put_object("juli/backups/test.txt", b"hello", content_type="text/plain")

        _method, _path, headers = self.s3.requests[-1]
        self.assertIn("authorization", headers)
        self.assertTrue(headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=key-id-123/"))
        self.assertIn("/eu-central-003/s3/aws4_request", headers["authorization"])
        self.assertIn("x-amz-date", headers)
        self.assertIn("x-amz-content-sha256", headers)

    def test_partial_env_config_disables_cloud_backup_and_redacts_secret(self) -> None:
        with patch.dict(
            os.environ,
            {
                "BOT_TOKEN": "tok",
                "AI_API_KEY": "key",
                "BACKUP_S3_ENDPOINT": "https://s3.eu-central-003.backblazeb2.com",
                "BACKUP_BUCKET": "only-bucket-no-keys",
            },
            clear=True,
        ):
            cfg = BotConfig.from_env()
        self.assertFalse(cfg.has_cloud_backup_config())

        self.s3.fail_get_status = 403
        with self.assertRaises(CloudBackupError) as ctx:
            restore_latest_backup(
                self.config,
                db_path=self.root / "new.db",
                persona_db_path=self.root / "new_persona.db",
                state_dir=self.state_dir,
                client=self.s3.make_client(),
            )
        self.assertNotIn("super-secret-app-key-xyz", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_multi_db_upload_change_detection_and_preserve_persona_entry(self) -> None:
        snap = self.memory.backup_database(backup_dir=self.state_dir)
        res1 = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )
        self.assertEqual(res1.status, "ok")
        self.assertEqual(set(res1.uploaded_dbs), {"conversations", "persona"})
        manifest = json.loads(self.s3.objects["juli/backups/latest.json"].decode("utf-8"))
        self.assertIn("conversations", manifest["databases"])
        self.assertIn("persona", manifest["databases"])

        # Same DBs -> zero PUTs
        put_count_before = sum(1 for m, _, _ in self.s3.requests if m == "PUT")
        res2 = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )
        self.assertEqual(res2.status, "skipped_unchanged")
        put_count_after = sum(1 for m, _, _ in self.s3.requests if m == "PUT")
        self.assertEqual(put_count_before, put_count_after)

        # Only persona changes -> only persona uploaded
        _create_persona_db(self.persona_path, name="AaravUpdated", day="2026-12-31")
        res3 = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )
        self.assertEqual(res3.status, "ok")
        self.assertEqual(res3.uploaded_dbs, ("persona",))

        # Conversations changes while local persona DB is absent -> previous persona manifest entry preserved
        self.persona_path.unlink()
        self.memory.add_message(1, "user", "Second message to trigger upload")
        snap2 = self.memory.backup_database(backup_dir=self.state_dir)
        res4 = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap2,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )
        self.assertEqual(res4.uploaded_dbs, ("conversations",))
        manifest2 = json.loads(self.s3.objects["juli/backups/latest.json"].decode("utf-8"))
        self.assertIn("persona", manifest2["databases"])

    def test_empty_db_overwrite_guard_blocks_unless_forced(self) -> None:
        snap = self.memory.backup_database(backup_dir=self.state_dir)
        upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )

        # Create a brand-new empty conversations DB (fresh host with no history)
        empty_dir = self.root / "empty"
        empty_memory = ConversationMemory(db_path=empty_dir / "conversations.db")
        empty_snap = empty_memory.backup_database(backup_dir=empty_dir / "backups")

        blocked = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=empty_snap,
            conversations_schema_version=empty_memory.get_schema_version(),
            persona_db_path=empty_dir / "missing_persona.db",
            state_dir=empty_dir / "backups",
            client=self.s3.make_client(),
        )
        self.assertEqual(blocked.status, "blocked_empty")

        forced = upload_backup_bundle(
            self.config,
            conversations_snapshot_path=empty_snap,
            conversations_schema_version=empty_memory.get_schema_version(),
            persona_db_path=empty_dir / "missing_persona.db",
            state_dir=empty_dir / "backups",
            force=True,
            client=self.s3.make_client(),
        )
        self.assertEqual(forced.status, "ok")

    def test_retention_pruning_keeps_latest_n_per_db(self) -> None:
        # Pre-seed 3 older snapshots for conversations
        self.s3.objects["juli/backups/conversations/snapshots/conversations-20261201T000000Z.db.gz"] = b"1"
        self.s3.objects["juli/backups/conversations/snapshots/conversations-20261202T000000Z.db.gz"] = b"2"
        self.s3.objects["juli/backups/conversations/snapshots/conversations-20261203T000000Z.db.gz"] = b"3"

        snap = self.memory.backup_database(backup_dir=self.state_dir)
        upload_backup_bundle(
            self.config,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )
        listed = list_remote_snapshots(self.config, client=self.s3.make_client())
        conv_snaps = [item["key"] for item in listed if item["db"] == "conversations"]
        # backup_cloud_keep_count=2
        self.assertEqual(len(conv_snaps), 2)
        self.assertIn("juli/backups/conversations/latest.db.gz", self.s3.objects)

    def test_restore_both_dbs_atomic_corruption_guard_and_encryption(self) -> None:
        enc_cfg = _make_config(backup_encryption_key="my-strong-passphrase")
        snap = self.memory.backup_database(backup_dir=self.state_dir)
        upload_backup_bundle(
            enc_cfg,
            conversations_snapshot_path=snap,
            conversations_schema_version=self.memory.get_schema_version(),
            persona_db_path=self.persona_path,
            state_dir=self.state_dir,
            client=self.s3.make_client(),
        )

        # Wrong passphrase must fail loudly and create NO target DBs
        target_dir = self.root / "restored"
        target_main = target_dir / "conversations.db"
        target_persona = target_dir / "juli_persona.db"
        wrong_cfg = _make_config(backup_encryption_key="wrong-passphrase")
        with self.assertRaises(CloudBackupError):
            restore_latest_backup(
                wrong_cfg,
                db_path=target_main,
                persona_db_path=target_persona,
                state_dir=target_dir / "backups",
                client=self.s3.make_client(),
            )
        self.assertFalse(target_main.exists())
        self.assertFalse(target_persona.exists())

        # Corrupt persona payload -> atomicity ensures conversations.db is NOT placed either
        manifest = json.loads(self.s3.objects["juli/backups/latest.json"].decode("utf-8"))
        persona_key = manifest["databases"]["persona"]["snapshot_key"]
        orig_persona_blob = self.s3.objects[persona_key]
        self.s3.objects[persona_key] = b"corrupted-bytes"
        with self.assertRaises(CloudBackupError):
            restore_latest_backup(
                enc_cfg,
                db_path=target_main,
                persona_db_path=target_persona,
                state_dir=target_dir / "backups",
                client=self.s3.make_client(),
            )
        self.assertFalse(target_main.exists())
        self.assertFalse(target_persona.exists())

        # Fix blob -> both DBs restore cleanly with data intact
        self.s3.objects[persona_key] = orig_persona_blob
        res = restore_latest_backup(
            enc_cfg,
            db_path=target_main,
            persona_db_path=target_persona,
            state_dir=target_dir / "backups",
            client=self.s3.make_client(),
        )
        self.assertEqual(res.status, "restored")
        self.assertEqual(set(res.restored_dbs), {"conversations", "persona"})
        restored_mem = ConversationMemory(db_path=target_main)
        msgs = restored_mem.get_history(1)
        self.assertEqual(msgs[0]["content"], "Remember my coffee order is black americano")
        self.assertEqual(_read_persona_name(target_persona), "Aarav")

        # Existing non-empty local DBs are not overwritten without force=True
        skipped = restore_latest_backup(
            enc_cfg,
            db_path=target_main,
            persona_db_path=target_persona,
            state_dir=target_dir / "backups",
            client=self.s3.make_client(),
        )
        self.assertEqual(skipped.status, "local_exists")

    def test_startup_restore_refuses_to_start_on_failure_and_allows_404(self) -> None:
        fresh_main = self.root / "boot" / "conversations.db"
        fresh_persona = self.root / "boot" / "juli_persona.db"
        stats = BotStats()

        # Any restore failure must raise SystemExit(1) and leave target DB absent
        def fail_restore(*_args, **_kwargs):
            raise CloudBackupError("checksum mismatch super-secret-app-key-xyz")

        with self.assertRaises(SystemExit) as ctx:
            bot_run.run_startup_cloud_restore(
                self.config,
                stats,
                db_path=fresh_main,
                persona_db_path=fresh_persona,
                restore_fn=fail_restore,
            )
        self.assertEqual(ctx.exception.code, 1)
        self.assertFalse(fresh_main.exists())
        self.assertFalse(fresh_persona.exists())

        # Empty bucket (404 -> not_found) proceeds cleanly
        not_found_res = restore_latest_backup(
            self.config,
            db_path=fresh_main,
            persona_db_path=fresh_persona,
            state_dir=self.root / "boot" / "backups",
            client=self.s3.make_client(),
        )
        self.assertEqual(not_found_res.status, "not_found")
        bot_run.run_startup_cloud_restore(
            self.config,
            stats,
            db_path=fresh_main,
            persona_db_path=fresh_persona,
            restore_fn=lambda *_a, **_kw: not_found_res,
        )

    def test_scheduler_backup_records_cloud_failure_without_breaking_local_backup(self) -> None:
        stats = BotStats()
        app = SimpleNamespace(
            bot_data={
                "memory": self.memory,
                "config": self.config,
                "stats": stats,
            }
        )
        with patch("juli.scheduler.upload_backup_bundle", side_effect=CloudBackupError("network down")):
            asyncio.run(_run_database_backup(app, attempts=1, prune_records=False))

        snap = stats.snapshot()
        self.assertIsNotNone(snap["last_backup_at"])
        self.assertEqual(snap["consecutive_backup_failures"], 0)
        self.assertEqual(snap["last_cloud_backup_status"], "failed")
        self.assertEqual(snap["consecutive_cloud_backup_failures"], 1)


if __name__ == "__main__":
    unittest.main()
