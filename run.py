from __future__ import annotations

import logging
from functools import partial

from dotenv import load_dotenv

# Load environment variables BEFORE importing any juli modules that read defaults.
load_dotenv()

from telegram import Update  # noqa: E402
from telegram.ext import ApplicationBuilder, CallbackQueryHandler, CommandHandler, MessageHandler, filters  # noqa: E402

from juli.config import BotConfig  # noqa: E402
from juli.handlers import (  # noqa: E402
    clear_command,
    export_command,
    greet_command,
    greetings_command,
    handle_confirmation_callback,
    handle_message,
    help_command,
    hooks_command,
    memory_command,
    notes_command,
    nudge_command,
    persona_command,
    privacy_command,
    releases_command,
    reminders_command,
    setcity_command,
    settz_command,
    start,
    status_command,
    today_command,
    todos_command,
    weather_command,
)
from juli.llm import create_client, generate_reply  # noqa: E402
from juli.memory import ConversationMemory  # noqa: E402
from juli.scheduler import post_init, post_shutdown  # noqa: E402
from juli.stats import BotStats  # noqa: E402
from juli.tools.registry import build_default_registry  # noqa: E402

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# Prevent HTTP clients from logging full Telegram bot token URLs or noisy search traffic.
for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "primp"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def main() -> None:
    try:
        config = BotConfig.from_env()
    except ValueError as exc:
        logger.error("%s", exc)
        return

    stats = BotStats()
    memory = ConversationMemory()
    imported = memory.migrate_legacy_persona_db(config.persona_db_path)
    if imported:
        logger.info("Migrated %d legacy persona record(s) into %s", imported, memory.db_path)

    if config.greeting_chat_id is not None:
        memory.upsert_subscriber(config.greeting_chat_id, enabled=True)
        logger.info("Registered GREETING_CHAT_ID=%s for Juli greetings", config.greeting_chat_id)

    registry = build_default_registry(config)
    client = create_client(
        api_key=config.ai_api_key,
        base_url=config.ai_base_url,
        timeout=config.llm_timeout_seconds,
    )
    llm_fn = partial(
        generate_reply,
        client=client,
        models=config.ai_models,
        system_prompt=config.system_prompt,
        stats=stats,
    )

    app = (
        ApplicationBuilder()
        .token(config.bot_token)
        .concurrent_updates(True)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["memory"] = memory
    app.bot_data["registry"] = registry
    app.bot_data["llm_client"] = client
    app.bot_data["llm_fn"] = llm_fn
    app.bot_data["stats"] = stats

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("greet", greet_command))
    app.add_handler(CommandHandler("today", today_command))
    app.add_handler(CommandHandler("releases", releases_command))
    app.add_handler(CommandHandler("weather", weather_command))
    app.add_handler(CommandHandler("setcity", setcity_command))
    app.add_handler(CommandHandler("settz", settz_command))
    app.add_handler(CommandHandler("greetings", greetings_command))
    app.add_handler(CommandHandler("persona", persona_command))
    app.add_handler(CommandHandler("nudge", nudge_command))
    app.add_handler(CommandHandler("memory", memory_command))
    app.add_handler(CommandHandler("notes", notes_command))
    app.add_handler(CommandHandler("todos", todos_command))
    app.add_handler(CommandHandler("reminders", reminders_command))
    app.add_handler(CommandHandler("hooks", hooks_command))
    app.add_handler(CommandHandler("privacy", privacy_command))
    app.add_handler(CommandHandler("export", export_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(CallbackQueryHandler(handle_confirmation_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info(
        "Juli (smart multi-tool PocketFlow assistant) is running (instance=%s, env=%s, models=%s, allowlist=%s, db_schema=v%d, journal=%s)...",
        stats.instance_id,
        config.app_env,
        ",".join(config.ai_models),
        "strict" if config.require_chat_allowlist else ("allowlisted" if config.allowed_chat_ids else "open"),
        memory.get_schema_version(),
        memory.get_journal_mode(),
    )
    # Handles SIGINT/SIGTERM gracefully and invokes post_shutdown (scheduler cancel, HTTP close, WAL checkpoint).
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
