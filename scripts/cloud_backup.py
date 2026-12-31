#!/usr/bin/env python3
"""Manual CLI helper for Backblaze B2 / S3-compatible Juli SQLite backups."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from juli.cloud_backup import (  # noqa: E402
    CloudBackupError,
    list_remote_snapshots,
    restore_latest_backup,
    upload_backup_bundle,
)
from juli.config import BotConfig  # noqa: E402
from juli.memory import DEFAULT_DB_PATH, ConversationMemory  # noqa: E402


def _load_backup_config() -> BotConfig:
    # Allow CLI usage without requiring Telegram/LLM keys if user only runs backup/restore locally.
    os.environ.setdefault("BOT_TOKEN", "cli-placeholder")
    os.environ.setdefault("AI_API_KEY", "cli-placeholder")
    cfg = BotConfig.from_env()
    if not cfg.has_cloud_backup_config():
        raise CloudBackupError(
            "Cloud backup is not configured. Set BACKUP_S3_ENDPOINT, BACKUP_BUCKET, BACKUP_KEY_ID, and BACKUP_APP_KEY."
        )
    return cfg


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def cmd_backup(args: argparse.Namespace) -> int:
    cfg = _load_backup_config()
    db_path = Path(os.getenv("DB_PATH") or DEFAULT_DB_PATH)
    memory = ConversationMemory(db_path=db_path)
    snap = memory.backup_database(keep=cfg.backup_keep_count)
    res = upload_backup_bundle(
        cfg,
        conversations_snapshot_path=snap,
        conversations_schema_version=memory.get_schema_version(),
        persona_db_path=cfg.persona_db_path,
        state_dir=snap.parent,
        force=args.force,
    )
    if res.status == "ok":
        print(
            f"Uploaded backup ({', '.join(res.uploaded_dbs)}) — {_format_size(res.stored_bytes)} "
            f"at {res.manifest_timestamp}"
        )
        return 0
    if res.status == "skipped_unchanged":
        print("Skipped upload: all present databases are unchanged since the last backup.")
        return 0
    print(f"Backup did not upload ({res.status}): {res.message}", file=sys.stderr)
    return 1


def cmd_list(_args: argparse.Namespace) -> int:
    cfg = _load_backup_config()
    items = list_remote_snapshots(cfg)
    if not items:
        print("No remote snapshots found.")
        return 0
    for obj in items:
        ts = obj.get("last_modified") or "-"
        size = _format_size(int(obj.get("size") or 0))
        print(f"[{obj['db']:13s}] {ts}  {size:>10s}  {obj['key']}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    cfg = _load_backup_config()
    db_path = Path(os.getenv("DB_PATH") or DEFAULT_DB_PATH)
    res = restore_latest_backup(
        cfg,
        db_path=db_path,
        persona_db_path=cfg.persona_db_path,
        force=args.force,
        only_db=args.db,
        snapshot_key=args.key,
    )
    if res.status == "restored":
        print(
            f"Restored ({', '.join(res.restored_dbs)}) — {_format_size(res.restored_bytes)} "
            f"(manifest={res.manifest_timestamp}, schema=v{res.schema_version})"
        )
        return 0
    if res.status == "not_found":
        print("No remote backup manifest found (404).", file=sys.stderr)
        return 1
    print("Skipped restore: local database(s) already exist (pass --force to overwrite).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Juli SQLite cloud backups (Backblaze B2 / S3-compatible).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Snapshot conversations.db (and juli_persona.db if present) and upload.")
    p_bak.add_argument("--force", action="store_true", help="Upload even if unchanged and bypass empty-DB guard.")
    p_bak.set_defaults(func=cmd_backup)

    p_list = sub.add_parser("list", help="List remote cloud snapshots.")
    p_list.set_defaults(func=cmd_list)

    p_res = sub.add_parser("restore", help="Restore database(s) from cloud backup with integrity verification.")
    p_res.add_argument("--db", choices=("conversations", "persona"), default=None, help="Restore only one DB.")
    p_res.add_argument("--key", default=None, help="Explicit remote snapshot key (requires --db).")
    p_res.add_argument("--force", action="store_true", help="Overwrite existing non-empty local database(s).")
    p_res.set_defaults(func=cmd_restore)

    args = parser.parse_args(argv)
    if args.command == "restore" and args.key and not args.db:
        parser.error("--key requires --db (conversations or persona).")

    try:
        return args.func(args)
    except CloudBackupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
