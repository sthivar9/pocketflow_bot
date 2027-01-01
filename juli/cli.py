"""Small operator CLI: ``python -m juli config check`` prints resolved config."""

from __future__ import annotations

import argparse
import sys

from juli.config import BotConfig, log_unknown_env_keys
from juli.tools.security import redact_secrets


def _redact(value: object) -> str:
    text = str(value)
    if not text:
        return "(unset)"
    # Tokens/keys are short-ish; redact anything that looks secret.
    return redact_secrets(text)


def format_config(config: BotConfig) -> str:
    """Render the resolved configuration with secrets redacted."""
    secrets = (config.bot_token, config.ai_api_key, config.keenable_api_key, config.github_token)
    lines = ["Juli resolved configuration:", ""]
    for field_name in (
        "ai_model",
        "ai_models",
        "ai_background_model",
        "ai_base_url",
        "default_city",
        "default_timezone",
        "allowed_chat_ids",
        "require_chat_allowlist",
        "greeting_chat_id",
        "schedule",
        "greeting_grace_minutes",
        "history_limit",
        "max_agent_steps",
        "tool_timeout_seconds",
        "turn_timeout_seconds",
        "llm_timeout_seconds",
        "llm_max_concurrency",
        "llm_background_max_concurrency",
        "analysis_batch_size",
        "analysis_idle_minutes",
        "monitor_interval_hours",
        "monitor_max_alerts_per_cycle",
        "outbox_max_attempts",
        "scheduler_max_concurrency",
        "quiet_hours_enabled",
        "quiet_hours_start",
        "quiet_hours_end",
        "weather_cache_ttl_minutes",
        "search_cache_ttl_minutes",
        "web_search_provider",
        "keenable_mode",
        "persona_mode",
        "backup_interval_hours",
        "backup_keep_count",
        "message_retention_days",
        "outbox_retention_days",
        "db_path",
        "webhooks_config_path",
        "morning_gk_enabled",
        "night_releases_enabled",
        "initiative_enabled_default",
        "github_token",
    ):
        value = getattr(config, field_name, None)
        if field_name in {"bot_token", "ai_api_key", "keenable_api_key", "github_token"}:
            rendered = "(set)" if value else "(unset)"
        else:
            rendered = redact_secrets(str(value), secrets)
        lines.append(f"  {field_name}: {rendered}")
    lines.append("")
    lines.append("Secret values are redacted; use .env for the real values.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="juli", description="Juli operator CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    config_parser = sub.add_parser("config", help="inspect configuration")
    config_sub = config_parser.add_subparsers(dest="config_command", required=True)
    config_sub.add_parser("check", help="print resolved config with secrets redacted")
    args = parser.parse_args(argv)

    if args.command == "config" and args.config_command == "check":
        # run.py loads dotenv before config; mirror that here.
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except Exception:
            pass
        log_unknown_env_keys()
        try:
            config = BotConfig.from_env()
        except ValueError as exc:
            print(f"Invalid configuration: {exc}", file=sys.stderr)
            return 1
        print(format_config(config))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
