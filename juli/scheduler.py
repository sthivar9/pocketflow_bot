from __future__ import annotations

import asyncio
import logging

from telegram.ext import Application

from juli.config import BotConfig
from juli.flows import run_greeting_flow
from juli.handlers import split_message
from juli.memory import ConversationMemory
from juli.time_utils import get_local_now

logger = logging.getLogger(__name__)


async def greeting_scheduler_loop(application: Application) -> None:
    """Checks every 30s and sends Juli's scheduled greetings with weather to subscribers."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    llm_fn = application.bot_data["llm_fn"]
    schedule = config.schedule
    sent_keys: set[tuple[int, str, str]] = set()

    logger.info("Juli greeting scheduler started with schedule=%s", schedule)
    while True:
        try:
            subscribers = await asyncio.to_thread(memory.list_active_subscribers)
            for sub in subscribers:
                chat_id = sub["chat_id"]
                tz_name = sub["timezone"]
                city = sub["city"]
                now = get_local_now(tz_name)
                hhmm = now.strftime("%H:%M")
                today = now.strftime("%Y-%m-%d")

                for period, target_time in schedule.items():
                    key = (chat_id, today, period)
                    if hhmm == target_time and key not in sent_keys:
                        sent_keys.add(key)
                        logger.info("Sending %s greeting to chat_id=%s (city=%s)", period, chat_id, city)
                        try:
                            greeting = await asyncio.to_thread(
                                run_greeting_flow,
                                period,
                                city,
                                timezone=tz_name,
                                now=now,
                                llm_fn=llm_fn,
                            )
                            for chunk in split_message(greeting):
                                await application.bot.send_message(chat_id=chat_id, text=chunk)
                        except Exception:
                            logger.exception("Failed to send %s greeting to chat_id=%s", period, chat_id)

            if len(sent_keys) > 500:
                valid_dates = {
                    get_local_now(sub["timezone"]).strftime("%Y-%m-%d")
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
