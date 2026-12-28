from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TimedOut
from telegram.ext import Application

from juli.config import BotConfig
from juli.flows import run_agent_flow, run_greeting_flow
from juli.formatter import send_formatted_to_chat
from juli.initiative.delivery import deliver_next_initiative
from juli.memory import ConversationMemory
from juli.monitor import analyze_chat_silently, collect_fresh_alerts_for_chat, format_alert_message
from juli.stats import BotStats
from juli.time_utils import _parse_hhmm, compute_next_run, get_local_now, is_in_quiet_hours
from juli.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _is_permanent_telegram_error(exc: Exception) -> bool:
    return isinstance(exc, (Forbidden, BadRequest))


async def deliver_with_outbox(
    bot,
    memory: ConversationMemory,
    config: BotConfig,
    chat_id: int,
    text: str,
    message_kind: str,
    idempotency_key: str,
    *,
    persist_history: bool = True,
    max_attempts: int | None = None,
    sleep_fn=asyncio.sleep,
) -> bool:
    """Persist outbound intent in outbox, deliver with retry/backoff, and save to history on success."""
    attempts_limit = max_attempts or config.outbox_max_attempts
    entry = await asyncio.to_thread(
        memory.enqueue_outbox_message,
        chat_id,
        idempotency_key,
        text,
        message_kind,
        max_attempts=attempts_limit,
    )
    if entry["status"] == "sent":
        return True
    if entry["status"] == "failed" and entry["attempts"] >= entry["max_attempts"]:
        return False

    outbox_id = int(entry["id"])
    for attempt in range(attempts_limit):
        await asyncio.to_thread(memory.mark_outbox_attempt, outbox_id)
        try:
            msg_ids = await send_formatted_to_chat(bot, chat_id, text)
            first_id = msg_ids[0] if msg_ids else None
            await asyncio.to_thread(memory.mark_outbox_sent, outbox_id, first_id)
            if persist_history:
                await asyncio.to_thread(
                    memory.add_message,
                    chat_id,
                    "assistant",
                    text,
                    telegram_message_id=first_id,
                    message_kind=message_kind,
                )
            return True
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if _is_permanent_telegram_error(exc):
                logger.warning("Permanent Telegram delivery error for chat_id=%s (%s)", chat_id, err_msg)
                await asyncio.to_thread(memory.mark_outbox_failed, outbox_id, err_msg, terminal=True)
                return False
            logger.warning(
                "Transient Telegram delivery error for chat_id=%s (attempt %d/%d): %s",
                chat_id,
                attempt + 1,
                attempts_limit,
                err_msg,
            )
            await asyncio.to_thread(memory.mark_outbox_failed, outbox_id, err_msg, terminal=False)
            if attempt + 1 < attempts_limit:
                delay = float(getattr(exc, "retry_after", 0) or (1.5 * (2 ** attempt)))
                if isinstance(exc, RetryAfter):
                    delay = float(exc.retry_after)
                elif isinstance(exc, (TimedOut, NetworkError)):
                    delay = max(1.0, min(delay, 10.0))
                await sleep_fn(min(delay, 15.0))
    return False


def _is_greeting_due_in_window(now_local: datetime, target_hhmm: str, grace_minutes: int) -> bool:
    """Return True if now_local is at or within grace_minutes after target_hhmm on the same day."""
    th, tm = _parse_hhmm(target_hhmm)
    target_dt = now_local.replace(hour=th, minute=tm, second=0, microsecond=0)
    delta_seconds = (now_local - target_dt).total_seconds()
    return 0 <= delta_seconds < grace_minutes * 60


async def _run_daily_greetings(
    application: Application,
    sent_keys: set[tuple[int, str, str]] | None = None,
    *,
    owner_id: str | None = None,
    now_utc: datetime | None = None,
) -> set[tuple[int, str, str]]:
    """Run due greetings using persistent scheduler_jobs leases and grace windows."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    llm_fn = application.bot_data["llm_fn"]
    stats: BotStats | None = application.bot_data.get("stats")
    worker_id = owner_id or (stats.instance_id if stats else "scheduler")
    schedule = config.schedule
    active_sent = sent_keys if sent_keys is not None else set()

    subscribers = await asyncio.to_thread(memory.list_active_subscribers)
    for sub in subscribers:
        chat_id = int(sub["chat_id"])
        if not config.is_chat_allowed(chat_id):
            continue
        tz_name = sub["timezone"]
        city = sub["city"]
        ref_utc = now_utc or datetime.now(timezone.utc)
        now_local = ref_utc.astimezone(get_local_now(tz_name).tzinfo)
        today = now_local.strftime("%Y-%m-%d")

        for period, target_time in schedule.items():
            if not _is_greeting_due_in_window(now_local, target_time, config.greeting_grace_minutes):
                continue

            job_key = f"greeting:{chat_id}:{today}:{period}"
            legacy_key = (chat_id, today, period)
            if legacy_key in active_sent:
                continue

            await asyncio.to_thread(
                memory.ensure_scheduler_job,
                job_key,
                "greeting",
                ref_utc.isoformat(),
                chat_id=chat_id,
            )
            claimed = await asyncio.to_thread(
                memory.claim_scheduler_job,
                job_key,
                worker_id,
                lease_seconds=180,
                now_utc=ref_utc,
            )
            if not claimed:
                continue

            active_sent.add(legacy_key)
            logger.info("Sending %s greeting to chat_id=%s (city=%s, job=%s)", period, chat_id, city, job_key)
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
                    now=now_local,
                    personality_traits=traits,
                    memory=memory,
                    include_daily_brief=True,
                    morning_gk_enabled=config.morning_gk_enabled,
                    night_releases_enabled=config.night_releases_enabled,
                    github_token=config.github_token,
                    llm_fn=llm_fn,
                )
                ok = await deliver_with_outbox(
                    application.bot,
                    memory,
                    config,
                    chat_id,
                    greeting,
                    f"greeting:{period}",
                    f"outbox:{job_key}",
                    persist_history=True,
                )
                if ok:
                    await asyncio.to_thread(memory.complete_scheduler_job, job_key, owner_id=worker_id)
                else:
                    await asyncio.to_thread(memory.fail_scheduler_job, job_key, "telegram_delivery_failed", terminal=True)
            except Exception as exc:
                logger.exception("Failed to send %s greeting to chat_id=%s", period, chat_id)
                await asyncio.to_thread(memory.fail_scheduler_job, job_key, str(exc), terminal=True)

    if len(active_sent) > 500:
        valid_dates = {
            get_local_now(sub["timezone"]).strftime("%Y-%m-%d")
            for sub in subscribers
            if sub["timezone"]
        }
        active_sent = {k for k in active_sent if k[1] in valid_dates}
    return active_sent


async def _run_due_reminders(application: Application, *, owner_id: str | None = None) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    registry: ToolRegistry = application.bot_data["registry"]
    llm_fn = application.bot_data["llm_fn"]
    stats: BotStats | None = application.bot_data.get("stats")
    worker_id = owner_id or (stats.instance_id if stats else "scheduler")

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
        job_key = f"reminder:{reminder_id}:{reminder['next_run_at']}"

        await asyncio.to_thread(
            memory.ensure_scheduler_job,
            job_key,
            "reminder",
            str(reminder["next_run_at"]),
            chat_id=chat_id,
        )
        claimed = await asyncio.to_thread(
            memory.claim_scheduler_job,
            job_key,
            worker_id,
            lease_seconds=180,
            now_utc=now_utc,
        )
        if not claimed:
            continue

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
            await asyncio.to_thread(memory.complete_scheduler_job, job_key, owner_id=worker_id)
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
                    stats=stats,
                )
                text = f"⏰ **Scheduled Update**\n\n{outcome.reply}"
            else:
                text = f"⏰ **Reminder:** {message}"

            ok = await deliver_with_outbox(
                application.bot,
                memory,
                config,
                chat_id,
                text,
                "reminder",
                f"outbox:{job_key}",
                persist_history=True,
            )
            if ok:
                await asyncio.to_thread(memory.complete_scheduler_job, job_key, owner_id=worker_id)
            else:
                await asyncio.to_thread(memory.fail_scheduler_job, job_key, "telegram_delivery_failed", terminal=True)
        except Exception as exc:
            logger.exception("Failed to execute reminder #%s for chat_id=%s", reminder_id, chat_id)
            await asyncio.to_thread(memory.fail_scheduler_job, job_key, str(exc), terminal=True)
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
        key = f"outbox:queued:{chat_id}:{queued[0]['id']}:{queued[-1]['id']}"
        ok = await deliver_with_outbox(
            application.bot,
            memory,
            config,
            chat_id,
            text,
            "alert",
            key,
            persist_history=True,
        )
        if ok:
            sent_total += len(queued)
            logger.info("Flushed %d queued quiet-hours alert(s) to chat_id=%s", len(queued), chat_id)

    return sent_total


async def _run_proactive_monitor(application: Application) -> None:
    """Check for fresh news/events matching monitored interests, respecting optional Quiet Hours."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    stats: BotStats | None = application.bot_data.get("stats")
    total_sent = 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H")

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
            first_title = alerts[0].get("title", "")[:24]
            ok = await deliver_with_outbox(
                application.bot,
                memory,
                config,
                chat_id,
                text,
                "alert",
                f"outbox:alert:{chat_id}:{stamp}:{hash(first_title) & 0xFFFFFFFF}",
                persist_history=True,
            )
            if ok:
                total_sent += len(alerts)
                logger.info("Sent %d proactive alert(s) to chat_id=%s", len(alerts), chat_id)
        except Exception as exc:
            logger.exception("Proactive monitor failed for chat_id=%s", chat_id)
            if stats:
                stats.record_error(f"monitor chat={chat_id}: {exc}")

    if stats:
        stats.record_monitor_run(total_sent)


async def _run_initiative_tick(application: Application) -> int:
    """Deliver at most one eligible proactive initiative message per opted-in chat."""
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    sent_count = 0

    chats = await asyncio.to_thread(memory.list_initiative_opted_in_chats)
    for chat_id in chats:
        async def _send(target_chat: int, text: str, kind: str, key: str) -> bool:
            return await deliver_with_outbox(
                application.bot,
                memory,
                config,
                target_chat,
                text,
                kind,
                key,
                persist_history=True,
            )

        sent, reason, _cand = await deliver_next_initiative(memory, config, chat_id, _send)
        if sent:
            sent_count += 1
            logger.info("Sent proactive initiative message to chat_id=%s", chat_id)
        elif reason not in {"quiet_hours", "min_gap", "daily_cap", "unanswered_limit", "not_opted_in"}:
            logger.debug("Initiative skipped for chat_id=%s (%s)", chat_id, reason)
    return sent_count


async def _run_database_backup(application: Application) -> None:
    memory: ConversationMemory = application.bot_data["memory"]
    config: BotConfig = application.bot_data["config"]
    stats: BotStats | None = application.bot_data.get("stats")
    try:
        dest = await asyncio.to_thread(memory.backup_database, keep=config.backup_keep_count)
        logger.info("Created SQLite online backup: %s", dest)
        if stats:
            stats.record_backup(str(dest))
        pruned = await asyncio.to_thread(
            memory.prune_old_records,
            message_days=config.message_retention_days,
            outbox_days=config.outbox_retention_days,
        )
        if any(pruned.values()):
            logger.info("Retention cleanup removed: %s", pruned)
    except Exception as exc:
        logger.exception("SQLite backup failed")
        if stats:
            stats.record_backup_failure(str(exc))


async def scheduler_loop(application: Application) -> None:
    """Isolated, lease-backed background scheduler for greetings, reminders, analysis, alerts, initiative, and backups."""
    config: BotConfig = application.bot_data["config"]
    stats: BotStats | None = application.bot_data.get("stats")
    sent_keys: set[tuple[int, str, str]] = set()
    now_init = datetime.now(timezone.utc)
    last_monitor_run = now_init
    last_backup_run = now_init
    last_initiative_run = now_init
    monitor_interval_seconds = config.monitor_interval_hours * 3600.0
    backup_interval_seconds = config.backup_interval_hours * 3600.0
    initiative_interval_seconds = 1800.0  # Check every 30 min; caps/gaps enforce real cadence.
    sem = asyncio.Semaphore(max(1, config.scheduler_max_concurrency))
    running_tasks: set[asyncio.Task] = set()

    def _spawn(name: str, coro) -> None:
        async def _runner() -> None:
            async with sem:
                try:
                    await coro
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Background job %s failed", name)
                    if stats:
                        stats.record_error(f"{name}: {exc}")

        task = asyncio.create_task(_runner(), name=f"juli-{name}")
        running_tasks.add(task)
        task.add_done_callback(running_tasks.discard)

    await _run_database_backup(application)

    logger.info(
        "Juli scheduler started (greetings=%s, grace=%dm, morning_gk=%s, night_releases=%s, monitor_every=%sh, quiet_hours=%s, backup_every=%sh)",
        config.schedule,
        config.greeting_grace_minutes,
        "on" if config.morning_gk_enabled else "off",
        "on" if config.night_releases_enabled else "off",
        config.monitor_interval_hours,
        f"{config.quiet_hours_start}-{config.quiet_hours_end}" if config.quiet_hours_enabled else "off",
        config.backup_interval_hours,
    )
    try:
        while True:
            try:
                if stats:
                    stats.record_scheduler_heartbeat(running_jobs=len(running_tasks))

                sent_keys = await _run_daily_greetings(application, sent_keys)
                await _run_due_reminders(application)
                _spawn("idle_analysis", _run_idle_analysis(application))

                if config.quiet_hours_enabled:
                    _spawn("flush_queued", _flush_queued_alerts(application))

                now_utc = datetime.now(timezone.utc)
                if (now_utc - last_initiative_run).total_seconds() >= initiative_interval_seconds:
                    last_initiative_run = now_utc
                    _spawn("initiative", _run_initiative_tick(application))

                if (now_utc - last_monitor_run).total_seconds() >= monitor_interval_seconds:
                    last_monitor_run = now_utc
                    _spawn("monitor", _run_proactive_monitor(application))

                if (now_utc - last_backup_run).total_seconds() >= backup_interval_seconds:
                    last_backup_run = now_utc
                    _spawn("backup", _run_database_backup(application))
            except asyncio.CancelledError:
                logger.info("Juli scheduler stopped")
                raise
            except Exception as exc:
                logger.exception("Unexpected error in Juli scheduler")
                if stats:
                    stats.record_error(f"scheduler: {exc}")

            await asyncio.sleep(30)
    finally:
        for task in list(running_tasks):
            task.cancel()
        if running_tasks:
            await asyncio.gather(*running_tasks, return_exceptions=True)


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
