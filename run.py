from __future__ import annotations

import logging
from functools import partial

from dotenv import load_dotenv
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

from juli.config import BotConfig
from juli.handlers import (
    clear_command,
    greet_command,
    greetings_command,
    handle_message,
    help_command,
    setcity_command,
    start,
    weather_command,
)
from juli.llm import create_client, generate_reply
from juli.memory import ConversationMemory
from juli.scheduler import post_init, post_shutdown

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def main() -> None:
    try:
        config = BotConfig.from_env()
    except ValueError as exc:
        logger.error("%s", exc)
        return

    memory = ConversationMemory()
    if config.greeting_chat_id is not None:
        memory.upsert_subscriber(config.greeting_chat_id, enabled=True)
        logger.info("Registered GREETING_CHAT_ID=%s for Juli greetings", config.greeting_chat_id)

    client = create_client(api_key=config.ai_api_key, base_url=config.ai_base_url)
    llm_fn = partial(
        generate_reply,
        client=client,
        model=config.ai_model,
        system_prompt=config.system_prompt,
    )

    app = (
        ApplicationBuilder()
        .token(config.bot_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.bot_data["config"] = config
    app.bot_data["memory"] = memory
    app.bot_data["llm_fn"] = llm_fn

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("greet", greet_command))
    app.add_handler(CommandHandler("weather", weather_command))
    app.add_handler(CommandHandler("setcity", setcity_command))
    app.add_handler(CommandHandler("greetings", greetings_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Juli (modular PocketFlow AI assistant) is running...")
    app.run_polling()


if __name__ == "__main__":
    main()