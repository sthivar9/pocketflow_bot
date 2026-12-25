from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime
from functools import partial
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from flow import run_chat_flow, run_greeting_flow
from llm import create_client, generate_reply
from memory import ConversationMemory, DEFAULT_CITY, DEFAULT_TIMEZONE
from weather import fetch_weather

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096

DEFAULT_SCHEDULE: dict[str, str] = {
    "morning": "08:00",
    "afternoon": "13:00",
    "evening": "18:00",
    "night": "22:00",
}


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


def get_greeting_schedule() -> dict[str, str]:
    return {
        "morning": os.getenv("MORNING_TIME", DEFAULT_SCHEDULE["morning"]).strip(),
        "afternoon": os.getenv("AFTERNOON_TIME", DEFAULT_SCHEDULE["afternoon"]).strip(),
        "evening": os.getenv("EVENING_TIME", DEFAULT_SCHEDULE["evening"]).strip(),
        "night": os.getenv("NIGHT_TIME", DEFAULT_SCHEDULE["night"]).strip(),
    }


def get_current_period(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    sub = await asyncio.to_thread(memory.upsert_subscriber, update.effective_chat.id, enabled=True)
    schedule = context.bot_data["schedule"]

    await update.message.reply_text(
        "Hi! I'm Juli, your friendly AI assistant.\n\n"
        f"I've turned on daily weather greetings for {sub['city']} ({sub['timezone']}):\n"
        f"- Morning: {schedule['morning']}\n"
        f"- Afternoon: {schedule['afternoon']}\n"
        f"- Evening: {schedule['evening']}\n"
        f"- Night: {schedule['night']}\n\n"
        "Use /setcity <city> to change your weather city, /greet to get a greeting now, "
        "/weather for live weather, or /help to see all commands!"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text(
        "I'm Juli! Here's what I can do:\n"
        "/start - Meet Juli & enable daily weather greetings\n"
        "/greet - Send a greeting with live weather right now\n"
        "/weather [city] - Check current weather\n"
        "/setcity <city> - Set your default city for weather greetings\n"
        "/greetings on|off - Turn scheduled greetings on or off\n"
        "/clear - Forget our conversation history in this chat\n"
        "/help - Show this help message\n\n"
        "Or just send me any message to chat!"
    )


async def setcity_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        await update.message.reply_text("Please provide a city name, e.g. /setcity Mumbai")
        return

    memory: ConversationMemory = context.bot_data["memory"]
    sub = await asyncio.to_thread(memory.upsert_subscriber, update.effective_chat.id, city=city)
    await update.message.reply_text(f"Got it! I'll check the weather for {sub['city']} during greetings.")


async def greetings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    choice = context.args[0].strip().lower() if context.args else ""
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id

    if choice == "on":
        await asyncio.to_thread(memory.upsert_subscriber, chat_id, enabled=True)
        await update.message.reply_text("Scheduled greetings are now ON! I'll check in with you and the weather.")
    elif choice == "off":
        await asyncio.to_thread(memory.disable_subscriber, chat_id)
        await update.message.reply_text("Scheduled greetings are now OFF. Send /greetings on anytime to resume!")
    else:
        sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
        status = "ON" if sub and sub["enabled"] else "OFF"
        await update.message.reply_text(
            f"Scheduled greetings are currently {status}.\n"
            "Use /greetings on or /greetings off to change it."
        )


async def weather_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        sub = await asyncio.to_thread(memory.get_subscriber, update.effective_chat.id)
        city = sub["city"] if sub else os.getenv("WEATHER_CITY", DEFAULT_CITY)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    try:
        report = await asyncio.to_thread(fetch_weather, city)
    except Exception:
        logger.exception("Failed to fetch weather for city=%s", city)
        await update.message.reply_text(
            f"Sorry, I couldn't fetch weather data for '{city}' right now. Please check the city name and try again."
        )
        return

    await update.message.reply_text(report)


async def greet_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    llm_fn = context.bot_data["llm_fn"]
    sub = await asyncio.to_thread(memory.get_subscriber, update.effective_chat.id)
    city = sub["city"] if sub else os.getenv("WEATHER_CITY", DEFAULT_CITY)
    tz_name = sub["timezone"] if sub else os.getenv("USER_TIMEZONE", DEFAULT_TIMEZONE)

    try:
        now = datetime.now(ZoneInfo(tz_name))
    except Exception:
        now = datetime.now(ZoneInfo(DEFAULT_TIMEZONE))
    period = get_current_period(now.hour)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    greeting = await asyncio.to_thread(run_greeting_flow, period, city, llm_fn=llm_fn)
    for chunk in split_message(greeting):
        await update.message.reply_text(chunk)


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


async def greeting_scheduler_loop(application: Application) -> None:
    """Checks every 30s and sends Juli's scheduled greetings with weather to subscribers."""
    memory: ConversationMemory = application.bot_data["memory"]
    llm_fn = application.bot_data["llm_fn"]
    schedule: dict[str, str] = application.bot_data["schedule"]
    sent_keys: set[tuple[int, str, str]] = set()

    logger.info("Juli greeting scheduler started with schedule=%s", schedule)
    while True:
        try:
            subscribers = await asyncio.to_thread(memory.list_active_subscribers)
            for sub in subscribers:
                chat_id = sub["chat_id"]
                tz_name = sub["timezone"]
                city = sub["city"]
                try:
                    now = datetime.now(ZoneInfo(tz_name))
                except Exception:
                    logger.warning("Invalid timezone %r for chat_id=%s; using %s", tz_name, chat_id, DEFAULT_TIMEZONE)
                    now = datetime.now(ZoneInfo(DEFAULT_TIMEZONE))

                hhmm = now.strftime("%H:%M")
                today = now.strftime("%Y-%m-%d")

                for period, target_time in schedule.items():
                    key = (chat_id, today, period)
                    if hhmm == target_time and key not in sent_keys:
                        sent_keys.add(key)
                        logger.info("Sending %s greeting to chat_id=%s (city=%s)", period, chat_id, city)
                        try:
                            greeting = await asyncio.to_thread(run_greeting_flow, period, city, llm_fn=llm_fn)
                            for chunk in split_message(greeting):
                                await application.bot.send_message(chat_id=chat_id, text=chunk)
                        except Exception:
                            logger.exception("Failed to send %s greeting to chat_id=%s", period, chat_id)

            # Prune stale keys from previous days so memory stays bounded.
            if len(sent_keys) > 500:
                valid_dates = {
                    datetime.now(ZoneInfo(sub["timezone"])).strftime("%Y-%m-%d")
                    for sub in subscribers
                    if sub["timezone"]
                }
                sent_keys = {k for k in sent_keys if k[1] in valid_dates}
        except asyncio.CancelledError:
            logger.info("Juli greeting scheduler stopped")
            raise
        except Exception:
            logger.exception("Unexpected error in Juli greeting scheduler")

        await asyncio.sleep(30)


async def post_init(application: Application) -> None:
    application.bot_data["scheduler_task"] = asyncio.create_task(greeting_scheduler_loop(application))


async def post_shutdown(application: Application) -> None:
    task: asyncio.Task | None = application.bot_data.get("scheduler_task")
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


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

    # Optional pre-registered chat ID from environment
    greeting_chat_id = os.getenv("GREETING_CHAT_ID", "").strip()
    if greeting_chat_id:
        try:
            memory.upsert_subscriber(int(greeting_chat_id), enabled=True)
            logger.info("Registered GREETING_CHAT_ID=%s for Juli greetings", greeting_chat_id)
        except ValueError:
            logger.warning("Invalid GREETING_CHAT_ID=%r; ignoring", greeting_chat_id)

    client = create_client(api_key=ai_api_key)
    llm_fn = partial(generate_reply, client=client)
    history_limit = get_history_limit()
    schedule = get_greeting_schedule()

    app = (
        ApplicationBuilder()
        .token(bot_token)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.bot_data["memory"] = memory
    app.bot_data["llm_fn"] = llm_fn
    app.bot_data["history_limit"] = history_limit
    app.bot_data["schedule"] = schedule

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("greet", greet_command))
    app.add_handler(CommandHandler("weather", weather_command))
    app.add_handler(CommandHandler("setcity", setcity_command))
    app.add_handler(CommandHandler("greetings", greetings_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Juli (PocketFlow AI assistant bot) is running...")
    app.run_polling()


if __name__ == "__main__":
    main()