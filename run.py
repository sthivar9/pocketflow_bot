from __future__ import annotations

import asyncio
import logging
import os
from functools import partial

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from flow import run_chat_flow
from llm import create_client, generate_reply
from memory import ConversationMemory

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


def split_message(text: str, max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Split long replies into chunks that fit within Telegram's message limit."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_length:
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at == -1:
            split_at = max_length
        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def get_history_limit() -> int:
    raw = os.getenv("MAX_HISTORY_MESSAGES", "20")
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid MAX_HISTORY_MESSAGES=%r; defaulting to 20", raw)
        return 20


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "Hi! I'm your friendly AI assistant.\n\n"
        "Just send me any message and I'll be happy to help.\n"
        "Use /help to see available commands, or /clear to start a fresh conversation."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "Available commands:\n"
        "/start - Welcome message\n"
        "/help - Show this help message\n"
        "/clear - Forget our conversation history in this chat\n\n"
        "Or just type anything to chat with me!"
    )


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    deleted = await asyncio.to_thread(memory.clear_history, chat_id)
    if deleted:
        await update.message.reply_text("All cleared! We're starting fresh.")
    else:
        await update.message.reply_text("Our conversation history is already empty.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not update.message.text:
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    llm_fn = context.bot_data["llm_fn"]
    history_limit: int = context.bot_data["history_limit"]

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    try:
        reply = await asyncio.to_thread(
            run_chat_flow,
            chat_id,
            user_text,
            memory,
            history_limit=history_limit,
            llm_fn=llm_fn,
        )
    except Exception:
        logger.exception("Failed to generate reply for chat_id=%s", chat_id)
        await update.message.reply_text(
            "Sorry, I ran into a hiccup trying to reply. Please try again in a moment."
        )
        return

    for chunk in split_message(reply):
        await update.message.reply_text(chunk)


def main() -> None:
    bot_token = os.getenv("BOT_TOKEN")
    if not bot_token:
        logger.error("BOT_TOKEN environment variable is not set")
        return

    ai_api_key = os.getenv("AI_API_KEY")
    if not ai_api_key:
        logger.error("AI_API_KEY environment variable is not set")
        return

    memory = ConversationMemory()
    client = create_client(api_key=ai_api_key)
    llm_fn = partial(generate_reply, client=client)
    history_limit = get_history_limit()

    app = ApplicationBuilder().token(bot_token).build()
    app.bot_data["memory"] = memory
    app.bot_data["llm_fn"] = llm_fn
    app.bot_data["history_limit"] = history_limit

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("PocketFlow AI assistant bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()