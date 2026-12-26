from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from telegram.ext import Application

from juli.config import BotConfig
from juli.flows import run_agent_flow, run_greeting_flow
from juli.formatter import send_formatted_to_chat
from juli.memory import ConversationMemory
from juli.monitor import analyze_chat_silently, collect_fresh_alerts_for_chat, format_alert_message
from juli.stats import BotStats
from juli.time_utils import compute_next_run, get_local_now, is_in_quiet_hours
from juli.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


async def _run_daily_greetings(
    application: Application,
    sent_keys: set[tuple[int, str, str]],
) -> set[tuple[int, str, str]]:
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
                        if config.is_chat_allowed(chat_id) and await asyncio.to_thread(memory.is_monitoring_enabled, chat_id)
                        else []
                    )
                    greeting = await asyncio.to_thread(
                        run_greeting_flow,
                        period,
                        city,
                        chat_id=chat_id,
                        timezone=tz_name,
                        now=now,
                        personality_traits=traits,
                        include_daily_brief=True,
                        morning_gk_enabled=config.morning_gk_enabled,
                        night_releases_enabled=config.night_releases_enabled,
                        github_token=config.github_token,
                        llm_fn=llm_fn,
                    )
                    await send_formatted_to_chat(application.bot, chat_id, greeting)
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
    stats: BotStats | None = application.bot_data.get("stats")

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
            except Exception as exc:
                logger.exception("Failed to advance schedule for reminder #%s; disabling", reminder_id)
                if stats:
                    stats.record_error(f"reminder #{reminder_id}: {exc}")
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
                text = f"⏰ **Scheduled Update**\n\n{outcome.reply}"
            else:
                text = f"⏰ **Reminder:** {message}"

            await send_formatted_to_chat(application.bot, chat_id, text)
        except Exception as exc:
            logger.exception("Failed to execute reminder #%s for chat_id=%s", reminder_id, chat_id)
            if stats:
                stats.record_error(f"reminder #{reminder_id}: {exc}")


async def _run_idle_analysis(application: Application) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    llm_fn = application.bot_data["llm_fn"]

    chats = await asyncio.to_thread(memory.list_chats_with_messages)
    for chat_id in chats:
        if not config.is_chat_allowed(chat_id):
            continue
        await asyncio.to_thread(analyze_chat_silently, memory, chat_id, config, llm_fn=llm_fn)


async def _flush_queued_alerts(application: Application) -> int:
    """Deliver alerts queued during Quiet Hours once the chat exits quiet hours."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    sent_total = 0

    chats = await asyncio.to_thread(memory.list_chats_with_queued_alerts)
    for chat_id in chats:
        if not config.is_chat_allowed(chat_id):
            continue
        sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
        tz_name = sub["timezone"] if sub else config.default_timezone
        if config.quiet_hours_enabled and is_in_quiet_hours(
            get_local_now(tz_name),
            config.quiet_hours_start,
            config.quiet_hours_end,
        ):
            continue
        queued = await asyncio.to_thread(memory.pop_queued_alerts, chat_id)
        if not queued:
            continue
        text = format_alert_message(queued, chat_id=chat_id)
        await send_formatted_to_chat(application.bot, chat_id, text)
        sent_total += len(queued)
        logger.info("Flushed %d queued quiet-hours alert(s) to chat_id=%s", len(queued), chat_id)

    return sent_total


async def _run_proactive_monitor(application: Application) -> None:
    """Check for fresh news/events matching monitored interests, respecting optional Quiet Hours."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    stats: BotStats | None = application.bot_data.get("stats")
    total_sent = 0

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

            sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
            tz_name = sub["timezone"] if sub else config.default_timezone
            if config.quiet_hours_enabled and is_in_quiet_hours(
                get_local_now(tz_name),
                config.quiet_hours_start,
                config.quiet_hours_end,
            ):
                await asyncio.to_thread(memory.queue_alerts, chat_id, alerts)
                logger.info(
                    "Queued %d alert(s) for chat_id=%s during quiet hours (%s–%s)",
                    len(alerts),
                    chat_id,
                    config.quiet_hours_start,
                    config.quiet_hours_end,
                )
                continue

            text = format_alert_message(alerts, chat_id=chat_id)
            await send_formatted_to_chat(application.bot, chat_id, text)
            total_sent += len(alerts)
            logger.info("Sent %d proactive alert(s) to chat_id=%s", len(alerts), chat_id)
        except Exception as exc:
            logger.exception("Proactive monitor failed for chat_id=%s", chat_id)
            if stats:
                stats.record_error(f"monitor chat={chat_id}: {exc}")

    if stats:
        stats.record_monitor_run(total_sent)


async def _run_database_backup(application: Application) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    stats: BotStats | None = application.bot_data.get("stats")
    try:
        dest = await asyncio.to_thread(memory.backup_database, keep=config.backup_keep_count)
        logger.info("Created SQLite online backup: %s", dest)
        if stats:
            stats.record_backup(str(dest))
    except Exception as exc:
        logger.exception("SQLite backup failed")
        if stats:
            stats.record_error(f"backup: {exc}")


async def scheduler_loop(application: Application) -> None:
    """Unified background loop for greetings, reminders/cron, analysis, alerts, and daily backups."""
    config: BotConfig = application.bot_data["config"]
    sent_keys: set[tuple[int, str, str]] = set()
    now_init = datetime.now(timezone.utc)
    last_monitor_run = now_init
    last_backup_run = now_init
    monitor_interval_seconds = config.monitor_interval_hours * 3600.0
    backup_interval_seconds = config.backup_interval_hours * 3600.0

    await _run_database_backup(application)

    logger.info(
        "Juli scheduler started (greetings=%s, morning_gk=%s, night_releases=%s, monitor_every=%sh, quiet_hours=%s, backup_every=%sh)",
        config.schedule,
        "on" if config.morning_gk_enabled else "off",
        "on" if config.night_releases_enabled else "off",
        config.monitor_interval_hours,
        f"{config.quiet_hours_start}-{config.quiet_hours_end}" if config.quiet_hours_enabled else "off",
        config.backup_interval_hours,
    )
    while True:
        try:
            sent_keys = await _run_daily_greetings(application, sent_keys)
            await _run_due_reminders(application)
            await _run_idle_analysis(application)
            if config.quiet_hours_enabled:
                await _flush_queued_alerts(application)

            now_utc = datetime.now(timezone.utc)
            if (now_utc - last_monitor_run).total_seconds() >= monitor_interval_seconds:
                last_monitor_run = now_utc
                await _run_proactive_monitor(application)

            if (now_utc - last_backup_run).total_seconds() >= backup_interval_seconds:
                last_backup_run = now_utc
                await _run_database_backup(application)
        except asyncio.CancelledError:
            logger.info("Juli scheduler stopped")
            raise
        except Exception as exc:
            logger.exception("Unexpected error in Juli scheduler")
            stats: BotStats | None = application.bot_data.get("stats")
            if stats:
                stats.record_error(f"scheduler: {exc}")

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

    llm_client = application.bot_data.get("llm_client")
    if llm_client is not None:
        try:
            llm_client.close()
            logger.info("Closed LLM HTTP client")
        except Exception:
            logger.debug("Error closing LLM client", exc_info=True)

    memory: ConversationMemory | None = application.bot_data.get("memory")
    if memory is not None:
        try:
            await asyncio.to_thread(memory.checkpoint)
            logger.info("SQLite WAL checkpoint completed")
        except Exception:
            logger.debug("Error checkpointing SQLite WAL", exc_info=True)
