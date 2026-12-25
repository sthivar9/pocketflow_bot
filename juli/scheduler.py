from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from telegram.ext import Application

from juli.config import BotConfig
from juli.flows import run_agent_flow, run_greeting_flow
from juli.handlers import split_message
from juli.memory import ConversationMemory
from juli.monitor import analyze_chat_silently, collect_fresh_alerts_for_chat, format_alert_message
from juli.time_utils import compute_next_run, get_local_now
from juli.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


async def _run_daily_greetings(application: Application, sent_keys: set[tuple[int, str, str]]) -> set[tuple[int, str, str]]:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    llm_fn = application.bot_data["llm_fn"]
    schedule = config.schedule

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
                    traits = (
                        await asyncio.to_thread(memory.list_personality_traits, chat_id)
                        if config.is_chat_allowed(chat_id)
                        else []
                    )
                    greeting = await asyncio.to_thread(
                        run_greeting_flow,
                        period,
                        city,
                        timezone=tz_name,
                        now=now,
                        personality_traits=traits,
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
    return sent_keys


async def _run_due_reminders(application: Application) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    registry: ToolRegistry = application.bot_data["registry"]
    llm_fn = application.bot_data["llm_fn"]

    now_utc = datetime.now(timezone.utc)
    due = await asyncio.to_thread(memory.get_due_reminders, now_utc.isoformat())

    for reminder in due:
        reminder_id = reminder["id"]
        chat_id = reminder["chat_id"]
        stype = reminder["schedule_type"]
        sval = reminder["schedule_value"]
        tz_name = reminder["timezone"]
        kind = reminder["kind"]
        message = reminder["message"]

        # Advance schedule first so slow tasks never double-fire.
        if stype == "once":
            await asyncio.to_thread(memory.update_reminder_run, reminder_id, next_run_at=None, active=False)
        else:
            try:
                next_dt = compute_next_run(stype, sval, tz_name, after=now_utc)
                await asyncio.to_thread(
                    memory.update_reminder_run,
                    reminder_id,
                    next_run_at=next_dt.isoformat() if next_dt else None,
                    active=bool(next_dt),
                )
            except Exception:
                logger.exception("Failed to advance schedule for reminder #%s; disabling", reminder_id)
                await asyncio.to_thread(memory.update_reminder_run, reminder_id, next_run_at=None, active=False)

        if not config.is_chat_allowed(chat_id):
            continue

        try:
            if kind == "task":
                sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
                city = sub["city"] if sub else config.default_city
                outcome = await asyncio.to_thread(
                    run_agent_flow,
                    chat_id,
                    message,
                    memory,
                    config,
                    registry=registry,
                    timezone=tz_name,
                    city=city,
                    now=get_local_now(tz_name),
                    llm_fn=llm_fn,
                    persist_history=False,
                    depth=1,
                )
                text = f"⏰ Scheduled update:\n\n{outcome.reply}"
            else:
                text = f"⏰ Reminder: {message}"

            for chunk in split_message(text):
                await application.bot.send_message(chat_id=chat_id, text=chunk)
        except Exception:
            logger.exception("Failed to execute reminder #%s for chat_id=%s", reminder_id, chat_id)


async def _run_idle_analysis(application: Application) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    llm_fn = application.bot_data["llm_fn"]

    chats = await asyncio.to_thread(memory.list_chats_with_messages)
    for chat_id in chats:
        if not config.is_chat_allowed(chat_id):
            continue
        await asyncio.to_thread(analyze_chat_silently, memory, chat_id, config, llm_fn=llm_fn)


async def _run_proactive_monitor(application: Application) -> None:
    """24/7 check for fresh news/events matching silently monitored interests/places/events."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]

    chats = await asyncio.to_thread(memory.list_chats_with_active_interests)
    for chat_id in chats:
        if not config.is_chat_allowed(chat_id):
            continue
        try:
            alerts = await asyncio.to_thread(
                collect_fresh_alerts_for_chat,
                memory,
                chat_id,
                max_alerts=config.monitor_max_alerts_per_cycle,
            )
            if not alerts:
                continue
            text = format_alert_message(alerts)
            for chunk in split_message(text):
                await application.bot.send_message(chat_id=chat_id, text=chunk)
            logger.info("Sent %d proactive alert(s) to chat_id=%s", len(alerts), chat_id)
        except Exception:
            logger.exception("Proactive monitor failed for chat_id=%s", chat_id)


async def scheduler_loop(application: Application) -> None:
    """Unified background loop for greetings, reminders/cron tasks, silent analysis, and 24/7 monitoring."""
    config: BotConfig = application.bot_data["config"]
    sent_keys: set[tuple[int, str, str]] = set()
    last_monitor_run = datetime.now(timezone.utc)
    monitor_interval_seconds = config.monitor_interval_hours * 3600.0

    logger.info(
        "Juli scheduler started (greetings=%s, monitor_every=%sh, 24/7 alerts enabled)",
        config.schedule,
        config.monitor_interval_hours,
    )
    while True:
        try:
            sent_keys = await _run_daily_greetings(application, sent_keys)
            await _run_due_reminders(application)
            await _run_idle_analysis(application)

            now_utc = datetime.now(timezone.utc)
            if (now_utc - last_monitor_run).total_seconds() >= monitor_interval_seconds:
                last_monitor_run = now_utc
                await _run_proactive_monitor(application)
        except asyncio.CancelledError:
            logger.info("Juli scheduler stopped")
            raise
        except Exception:
            logger.exception("Unexpected error in Juli scheduler")

        await asyncio.sleep(30)


async def post_init(application: Application) -> None:
    application.bot_data["scheduler_task"] = asyncio.create_task(scheduler_loop(application))


async def post_shutdown(application: Application) -> None:
    task: asyncio.Task | None = application.bot_data.get("scheduler_task")
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
