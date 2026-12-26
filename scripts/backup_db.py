from __future__ import annotations

import argparse
import os
from pathlib import Path

from juli.memory import DEFAULT_DB_PATH, ConversationMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a rolling SQLite online backup for Juli.")
    parser.add_argument(
        "--db-path",
        default=os.getenv("DB_PATH") or str(DEFAULT_DB_PATH),
        help="Path to source SQLite database.",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Destination backup directory (defaults to <db_dir>/backups).",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=7,
        help="Number of rolling snapshots to keep (default: 7).",
    )
    args = parser.parse_args()

    memory = ConversationMemory(db_path=Path(args.db_path))
    dest = memory.backup_database(backup_dir=args.backup_dir, keep=args.keep)
    print(f"Backup created: {dest}")


if __name__ == "__main__":
    main()
