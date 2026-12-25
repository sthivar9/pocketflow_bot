from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from juli.config import BotConfig
from juli.flows import run_chat_flow, run_greeting_flow
from juli.memory import ConversationMemory
from juli.time_utils import format_timezone_label, get_current_period, get_local_now
from juli.weather import fetch_weather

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


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    sub = await asyncio.to_thread(memory.upsert_subscriber, update.effective_chat.id, enabled=True)
    schedule = config.schedule
    tz_label = format_timezone_label(sub["timezone"])

    await update.message.reply_text(
        "Hi! I'm Juli, your friendly assistant! 😊\n\n"
        f"I've turned on daily greetings with weather for {sub['city']} ({tz_label}):\n"
        f"☀️ Morning: {schedule['morning']} {tz_label}\n"
        f"🌤️ Afternoon: {schedule['afternoon']} {tz_label}\n"
        f"🌆 Evening: {schedule['evening']} {tz_label}\n"
        f"🌙 Night: {schedule['night']} {tz_label}\n\n"
        "Use /setcity <city> to change your city, /greet to say hi now, "
        "/weather for live weather, or /help for all commands! ✨"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "I'm Juli, your friendly assistant! 😊 Here's what I can do:\n"
        "/start - Meet Juli & enable daily weather greetings\n"
        "/greet - Send a greeting with live weather right now\n"
        "/weather [city] - Check current weather\n"
        "/setcity <city> - Set your default city for weather & chat\n"
        "/greetings on|off - Turn scheduled greetings on or off\n"
        "/clear - Forget our conversation history in this chat\n"
        "/help - Show this help message\n\n"
        "Or just send me any message to chat! 💬"
    )


async def setcity_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        await update.message.reply_text("Please provide a city name, e.g. /setcity Mumbai 🏙️")
        return

    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    sub = await asyncio.to_thread(memory.upsert_subscriber, chat_id, city=city)
    await asyncio.to_thread(memory.add_message, chat_id, "user", f"My city is {sub['city']}.")
    await asyncio.to_thread(
        memory.add_message,
        chat_id,
        "assistant",
        f"Got it! I'll remember that your city is {sub['city']}! 😊",
    )
    await update.message.reply_text(
        f"Got it! I'll remember {sub['city']} and check the weather there during greetings! 🌍😊"
    )


async def greetings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    choice = context.args[0].strip().lower() if context.args else ""
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id

    if choice == "on":
        await asyncio.to_thread(memory.upsert_subscriber, chat_id, enabled=True)
        await update.message.reply_text("Scheduled greetings are now ON! 😊 I'll check in with you and the weather! 🌤️")
    elif choice == "off":
        await asyncio.to_thread(memory.disable_subscriber, chat_id)
        await update.message.reply_text("Scheduled greetings are now OFF. Send /greetings on anytime to resume! 😊")
    else:
        sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
        status = "ON" if sub and sub["enabled"] else "OFF"
        await update.message.reply_text(
            f"Scheduled greetings are currently {status}.\n"
            "Use /greetings on or /greetings off to change it! 😊"
        )


async def weather_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        sub = await asyncio.to_thread(memory.get_subscriber, update.effective_chat.id)
        city = sub["city"] if sub else config.default_city

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    try:
        report = await asyncio.to_thread(fetch_weather, city)
    except Exception:
        logger.exception("Failed to fetch weather for city=%s", city)
        await update.message.reply_text(
            f"Sorry, I couldn't fetch weather data for '{city}' right now. 😅 Please check the city name and try again!"
        )
        return

    await update.message.reply_text(f"🌤️ {report}")


async def greet_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    llm_fn = context.bot_data["llm_fn"]
    sub = await asyncio.to_thread(memory.get_subscriber, update.effective_chat.id)
    city = sub["city"] if sub else config.default_city
    tz_name = sub["timezone"] if sub else config.default_timezone

    now = get_local_now(tz_name)
    period = get_current_period(now.hour)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    greeting = await asyncio.to_thread(
        run_greeting_flow,
        period,
        city,
        timezone=tz_name,
        now=now,
        llm_fn=llm_fn,
    )
    for chunk in split_message(greeting):
        await update.message.reply_text(chunk)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    deleted = await asyncio.to_thread(memory.clear_history, chat_id)
    if deleted:
        await update.message.reply_text("All cleared! 😊 We're starting fresh! ✨")
    else:
        await update.message.reply_text("Our conversation history is already empty! 😊")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not update.message.text:
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    llm_fn = context.bot_data["llm_fn"]
    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    city = sub["city"] if sub else config.default_city
    now = get_local_now(tz_name)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    try:
        reply = await asyncio.to_thread(
            run_chat_flow,
            chat_id,
            user_text,
            memory,
            history_limit=config.history_limit,
            timezone=tz_name,
            city=city,
            now=now,
            llm_fn=llm_fn,
        )
    except Exception:
        logger.exception("Failed to generate reply for chat_id=%s", chat_id)
        await update.message.reply_text(
            "Sorry, I ran into a hiccup trying to reply. 😅 Please try again in a moment!"
        )
        return

    for chunk in split_message(reply):
        await update.message.reply_text(chunk)
