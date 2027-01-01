from __future__ import annotations

import asyncio
import io
import json
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from juli.agent.policy import authorize_chat
from juli.config import BotConfig
from juli.flows import run_agent_flow, run_greeting_flow
from juli.formatter import (
    edit_formatted_message,
    send_formatted_reply,
    split_raw_text,
)
from juli.initiative.delivery import deliver_next_initiative
from juli.memory import ConversationMemory
from juli.monitor import analyze_chat_silently
from juli.persona import get_persona_summary
from juli.scheduler import deliver_with_outbox
from juli.stats import BotStats
from juli.time_utils import format_timezone_label, format_utc_for_display, get_current_period, get_local_now
from juli.tools.daily_briefs import (
    fetch_on_this_day,
    fetch_today_releases,
    format_on_this_day_text,
    format_releases_text,
)
from juli.tools.registry import ToolContext, ToolRegistry
from juli.tools.weather import fetch_weather
from juli.tools.webhooks import _describe_actions

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


def split_message(text: str, max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Split long replies into chunks that fit within Telegram's message limit."""
    return split_raw_text(text, max_length=max_length)


def _format_uptime(seconds: int) -> str:
    return str(timedelta(seconds=max(0, seconds)))


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _confirmation_keyboard(token: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Confirm", callback_data=f"confirm:{token}"),
                InlineKeyboardButton("❌ Cancel", callback_data=f"cancel:{token}"),
            ]
        ]
    )


async def _ensure_authorized(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    action: str,
) -> bool:
    """Centralized authorization guard enforced across commands, messages, and subscriptions."""
    if not update.effective_chat:
        return False
    config: BotConfig = context.bot_data["config"]
    decision = authorize_chat(config, update.effective_chat.id, action=action)
    if not decision.allowed:
        if update.message:
            await send_formatted_reply(update.message, decision.reason)
        return False
    return True


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "subscribing to Juli"):
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    sub = await asyncio.to_thread(memory.upsert_subscriber, update.effective_chat.id, enabled=True)
    schedule = config.schedule
    tz_label = format_timezone_label(sub["timezone"])

    text = (
        "Hi! I'm **Juli**, your friendly assistant! 😊\n\n"
        f"I've turned on daily greetings with weather for **{sub['city']}** ({tz_label}):\n"
        f"- ☀️ **Morning ({schedule['morning']} {tz_label})** — weather + today's special days, history & exam GK\n"
        f"- 🌤️ **Afternoon ({schedule['afternoon']} {tz_label})** — weather & lunch check-in\n"
        f"- 🌆 **Evening ({schedule['evening']} {tz_label})** — weather & dinner check-in\n"
        f"- 🌙 **Night ({schedule['night']} {tz_label})** — sleep reminder + top 5 major software/product releases\n\n"
        "Ask me anything — web search, GitHub repos/releases, news, Indian stocks, notes, to-dos, reminders, or connected apps! ✨\n"
        "Use /help anytime. 💬\n"
        "_Proactive check-ins stay OFF until you run `/nudge on`._"
    )
    await send_formatted_reply(update.message, text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    if update.effective_chat and not await _ensure_authorized(update, context, "using Juli"):
        return
    text = (
        "I'm **Juli**, your friendly assistant! 😊\n\n"
        "**Daily Briefs & Greetings**\n"
        "- /start — Meet Juli & enable daily greetings\n"
        "- /greet — Greeting with weather (+ morning GK / night releases)\n"
        "- /today — Today's special day, festivals, inventions & exam GK\n"
        "- /releases — Today's major software & product releases (max 5)\n"
        "- /weather `[city]` — Weather, 3-day forecast, UV & AQI\n"
        "- /setcity `<city>` — Set your default city\n"
        "- /settz `<timezone>` — Set your timezone (default: IST)\n"
        "- /greetings `on|off` — Enable or pause scheduled greetings\n\n"
        "**Memory, Productivity & Tools**\n"
        "- /memory `[delete <id>]` — View or remove long-term facts\n"
        "- /notes — View saved notes\n"
        "- /todos — View active to-do items\n"
        "- /reminders `[delete <id>]` — View or remove reminders & cron tasks\n"
        "- /hooks — List configured external app webhooks\n\n"
        "**Persona & Proactive Check-ins**\n"
        "- /persona `status|on|off|tone|playful|reset` — Manage Juli's persona\n"
        "- /nudge `on|off|status|frequency|test` — Control opt-in proactive nudges\n\n"
        "**Privacy & System**\n"
        "- /privacy `on|off|reset` — Pause, resume, or wipe inferred profile\n"
        "- /export — Download your saved data as JSON\n"
        "- /status — Health, models, DB size, outbox & scheduler info\n"
        "- /clear — Clear chat history (long-term facts stay saved)\n\n"
        "_Or just chat naturally — I can search the web, GitHub, stocks, and use tools for you!_ 💬✨"
    )
    await send_formatted_reply(update.message, text)


async def today_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/today"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    chat_id = update.effective_chat.id
    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    now = get_local_now(tz_name)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    data = await asyncio.to_thread(fetch_on_this_day, now)
    card = format_on_this_day_text(data, chat_id=chat_id)
    if not card:
        await send_formatted_reply(
            update.message,
            "I couldn't fetch today's special days & GK capsule right now. 😅 Please try again shortly!",
        )
        return
    await send_formatted_reply(update.message, card)


async def releases_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/releases"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    chat_id = update.effective_chat.id
    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    now = get_local_now(tz_name)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    releases = await asyncio.to_thread(
        fetch_today_releases,
        max_items=5,
        github_token=config.github_token or None,
    )
    card = format_releases_text(releases, date_label=now.strftime("%B %d"), chat_id=chat_id)
    if not card:
        await send_formatted_reply(
            update.message,
            "No major software or product releases showed up in the last 24–36 hours. 😴 Check back later!",
        )
        return
    await send_formatted_reply(update.message, card)


async def setcity_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/setcity"):
        return
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        await send_formatted_reply(update.message, "Please provide a city name, e.g. `/setcity Mumbai` 🏙️")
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
    await send_formatted_reply(
        update.message,
        f"Got it! I'll remember **{sub['city']}** and check the weather there during greetings! 🌍😊",
    )


async def settz_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/settz"):
        return
    tz_input = " ".join(context.args).strip() if context.args else ""
    if not tz_input:
        await send_formatted_reply(
            update.message,
            "Please provide an IANA timezone or `IST`, e.g. `/settz IST` or `/settz America/New_York` 🕒",
        )
        return

    normalized = "Asia/Kolkata" if tz_input.upper() == "IST" else tz_input
    try:
        ZoneInfo(normalized)
    except Exception:
        await send_formatted_reply(
            update.message,
            f"Sorry, `{tz_input}` doesn't look like a valid timezone. Try `IST`, `Asia/Kolkata`, `UTC`, or `Europe/London`. 😅",
        )
        return

    memory: ConversationMemory = context.bot_data["memory"]
    sub = await asyncio.to_thread(memory.upsert_subscriber, update.effective_chat.id, timezone=normalized)
    label = format_timezone_label(sub["timezone"])
    await send_formatted_reply(update.message, f"Timezone updated to **{label}**! 🕒😊")


async def greetings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/greetings"):
        return
    choice = context.args[0].strip().lower() if context.args else ""
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id

    if choice == "on":
        await asyncio.to_thread(memory.upsert_subscriber, chat_id, enabled=True)
        await send_formatted_reply(update.message, "Scheduled greetings are now **ON**! 😊 I'll check in with you and the weather! 🌤️")
    elif choice == "off":
        await asyncio.to_thread(memory.disable_subscriber, chat_id)
        await send_formatted_reply(update.message, "Scheduled greetings are now **OFF**. Send `/greetings on` anytime to resume! 😊")
    else:
        sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
        status = "ON" if sub and sub["enabled"] else "OFF"
        await send_formatted_reply(
            update.message,
            f"Scheduled greetings are currently **{status}**.\nUse `/greetings on` or `/greetings off` to change it! 😊",
        )


async def persona_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "persona controls"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    args = context.args or []
    subcmd = args[0].strip().lower() if args else "status"

    if subcmd == "on":
        await asyncio.to_thread(memory.update_persona_state, chat_id, enabled=True)
        await send_formatted_reply(update.message, "Persona mode is now **ON**. 😊")
        return
    if subcmd == "off":
        await asyncio.to_thread(memory.update_persona_state, chat_id, enabled=False)
        await send_formatted_reply(update.message, "Persona mode is now **OFF**. Juli will use her default friendly tone. 😊")
        return
    if subcmd == "tone":
        tone = " ".join(args[1:]).strip()[:60]
        if not tone:
            await send_formatted_reply(update.message, "Usage: `/persona tone <preferred style>` (e.g. `calm`, `concise`, `friendly`).")
            return
        await asyncio.to_thread(memory.update_persona_state, chat_id, preferred_tone=tone)
        await send_formatted_reply(update.message, f"Saved your preferred tone: **{tone}**. ✨")
        return
    if subcmd == "playful" and len(args) >= 2 and args[1].lower() in {"on", "off"}:
        enabled = args[1].lower() == "on"
        await asyncio.to_thread(memory.update_persona_state, chat_id, playful_opt_in=enabled)
        state = "ON" if enabled else "OFF"
        await send_formatted_reply(update.message, f"Light playful banter opt-in is now **{state}**.")
        return
    if subcmd == "reset":
        counts = await asyncio.to_thread(memory.reset_persona_state, chat_id)
        await send_formatted_reply(
            update.message,
            "🔄 **Persona progression reset.**\n"
            f"- Days cleared: **{counts['persona_days']}**\n"
            f"- State cleared: **{counts['persona_state']}**",
        )
        return

    summary = await asyncio.to_thread(get_persona_summary, chat_id, memory=memory)
    lines = [
        "🎭 **Juli Persona Status**",
        f"- Enabled: `{'ON' if summary['enabled'] else 'OFF'}`",
        f"- Stage: **{summary['stage']}** (`{summary['distinct_days']}` distinct day(s))",
        f"- Preferred tone: `{summary['preferred_tone'] or 'default'}`",
        f"- Playful opt-in: `{'ON' if summary['playful_opt_in'] else 'OFF'}`",
        "\n_Commands: `/persona on|off|status|tone <text>|playful on|off|reset`_",
    ]
    await send_formatted_reply(update.message, "\n".join(lines))


async def nudge_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "proactive nudge controls"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    chat_id = update.effective_chat.id
    args = context.args or []
    subcmd = args[0].strip().lower() if args else "status"

    if subcmd == "on":
        await asyncio.to_thread(memory.set_initiative_enabled, chat_id, True)
        await send_formatted_reply(
            update.message,
            "Proactive check-ins are now **ON**. 😊\n"
            f"Respects quiet hours (`{config.initiative_quiet_hours_start}–{config.initiative_quiet_hours_end}`), "
            f"daily cap (`{config.initiative_max_per_day}`), and stops after `{config.initiative_max_unanswered}` unanswered message.",
        )
        return
    if subcmd == "off":
        await asyncio.to_thread(memory.set_initiative_enabled, chat_id, False)
        await send_formatted_reply(update.message, "Proactive check-ins are now **PAUSED** immediately. 🔒")
        return
    if subcmd == "frequency" and len(args) >= 2:
        freq = args[1].strip().lower()
        if freq not in {"low", "normal"}:
            await send_formatted_reply(update.message, "Usage: `/nudge frequency low|normal`.")
            return
        await asyncio.to_thread(memory.set_initiative_frequency, chat_id, freq)
        await send_formatted_reply(update.message, f"Proactive check-in frequency set to **{freq}**.")
        return
    if subcmd == "test":
        async def _send(target_chat: int, text: str, kind: str, key: str) -> bool:
            return await deliver_with_outbox(
                context.bot,
                memory,
                config,
                target_chat,
                text,
                kind,
                key,
                persist_history=True,
            )

        sent, reason, _cand = await deliver_next_initiative(
            memory,
            config,
            chat_id,
            _send,
            bypass_caps=True,
        )
        if not sent:
            await send_formatted_reply(update.message, f"⚠️ Couldn't send test nudge (`{reason}`).")
        return

    settings = await asyncio.to_thread(
        memory.get_initiative_settings,
        chat_id,
        default_enabled=config.initiative_enabled_default,
    )
    sent_today = await asyncio.to_thread(memory.count_initiative_sent_today, chat_id=chat_id)
    lines = [
        "🔔 **Proactive Check-ins (`/nudge`)**",
        f"- Status: `{'ON' if settings['enabled'] else 'OFF'}`",
        f"- Frequency: `{settings['frequency']}`",
        f"- Sent today: **{sent_today}** / `{1 if settings['frequency'] == 'low' else config.initiative_max_per_day}`",
        f"- Unanswered count: **{settings['unanswered_count']}** / `{config.initiative_max_unanswered}`",
        f"- Quiet hours: `{config.initiative_quiet_hours_start}–{config.initiative_quiet_hours_end}`",
        "\n_Commands: `/nudge on|off|status|frequency low|normal|test`_",
    ]
    await send_formatted_reply(update.message, "\n".join(lines))


async def privacy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "privacy controls"):
        return

    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    choice = context.args[0].strip().lower() if context.args else ""

    if choice == "on":
        await asyncio.to_thread(memory.set_monitoring_enabled, chat_id, True)
        await send_formatted_reply(update.message, "Silent interest & alert monitoring is now **ON**. 😊")
    elif choice == "off":
        await asyncio.to_thread(memory.set_monitoring_enabled, chat_id, False)
        await send_formatted_reply(
            update.message,
            "Silent interest & alert monitoring is now **PAUSED**. Your existing notes and facts are untouched. 🔒",
        )
    elif choice == "reset":
        counts = await asyncio.to_thread(memory.reset_inferred_profile, chat_id)
        await send_formatted_reply(
            update.message,
            "🧹 **Cleared your inferred profile data!**\n"
            f"- Interests removed: **{counts['interests']}**\n"
            f"- Personality traits removed: **{counts['personality_traits']}**\n"
            f"- Seen alerts cleared: **{counts['seen_alerts']}**\n"
            f"- Queued alerts cleared: **{counts['queued_alerts']}**\n\n"
            "_Your explicit facts, notes, to-dos, and reminders were kept. "
            "Use `/persona reset` if you also want to reset persona progression._",
        )
    else:
        enabled = await asyncio.to_thread(memory.is_monitoring_enabled, chat_id)
        state = "ON" if enabled else "PAUSED"
        await send_formatted_reply(
            update.message,
            f"Silent interest monitoring is currently **{state}**.\n"
            "Use `/privacy on`, `/privacy off`, or `/privacy reset`.\n"
            "_Note: `/privacy reset` clears inferred interests/traits only — not explicit facts or notes._",
        )


async def export_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "data export"):
        return

    memory: ConversationMemory = context.bot_data["memory"]
    chat_id = update.effective_chat.id
    data = await asyncio.to_thread(memory.export_chat_data, chat_id)
    payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    buf = io.BytesIO(payload)
    buf.name = f"juli_export_{chat_id}.json"
    await update.message.reply_document(
        document=buf,
        filename=buf.name,
        caption="Here's a JSON export of your saved facts, notes, to-dos, reminders, persona, initiative, and settings! 📦😊",
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "the status command"):
        return

    config: BotConfig = context.bot_data["config"]
    chat_id = update.effective_chat.id
    memory: ConversationMemory = context.bot_data["memory"]
    stats: BotStats | None = context.bot_data.get("stats")
    snap = stats.snapshot() if stats else None

    db_bytes = await asyncio.to_thread(memory.get_db_size_bytes)
    journal_mode = await asyncio.to_thread(memory.get_journal_mode)
    schema_ver = await asyncio.to_thread(memory.get_schema_version)
    reminders = await asyncio.to_thread(memory.list_reminders, chat_id, active_only=True)
    outbox = await asyncio.to_thread(memory.get_outbox_stats)
    jobs = await asyncio.to_thread(memory.get_scheduler_job_counts)
    init_today = await asyncio.to_thread(memory.count_initiative_sent_today, chat_id=chat_id)
    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    tz_label = format_timezone_label(tz_name)

    if config.web_search_provider == "ddgs":
        search_desc = "ddgs"
    elif config.web_search_provider == "keenable":
        search_desc = f"keenable ({'keyed' if config.keenable_api_key else 'keyless'}, {config.keenable_mode})"
    else:
        search_desc = f"auto (keenable {'keyed' if config.keenable_api_key else 'keyless'} -> ddgs)"

    lines = [
        "📊 **Juli System Status**",
        f"- Models: `{', '.join(config.ai_models)}`",
        f"- Search: `{search_desc}`",
        f"- DB: `{_format_bytes(db_bytes)}` (mode=`{journal_mode}`, schema=`v{schema_ver}`)",
        f"- Allowlist: `{'STRICT' if config.require_chat_allowlist else 'OPEN'}` ({len(config.allowed_chat_ids)} chat(s))",
        f"- Quiet hours: `{config.quiet_hours_start}–{config.quiet_hours_end} {tz_label}`" if config.quiet_hours_enabled else "- Quiet hours: `OFF (24/7 alerts)`",
        f"- Morning GK: `{'ON' if config.morning_gk_enabled else 'OFF'}` | Night Releases: `{'ON' if config.night_releases_enabled else 'OFF'}`",
        f"- Active reminders/tasks: **{len(reminders)}** | Initiative sent today: **{init_today}**",
        f"- Outbox: pending=`{outbox['pending']}`, sent=`{outbox['sent']}`, failed=`{outbox['failed']}`",
        f"- Jobs: pending=`{jobs['pending']}`, running=`{jobs['claimed']}`, failed=`{jobs['failed']}`",
    ]
    if reminders:
        nxt = format_utc_for_display(reminders[0]["next_run_at"], reminders[0]["timezone"])
        lines.append(f"- Next scheduled job: `{nxt}`")

    if snap:
        lines.append(f"- Instance: `{snap['instance_id']}` | Uptime: `{_format_uptime(snap['uptime_seconds'])}`")
        lines.append(
            f"- Messages: **{snap['total_messages']}** | Turn avg/last: `{snap['avg_turn_ms']}ms` / `{snap['last_turn_ms']}ms`"
        )
        lines.append(
            f"- LLM calls: **{snap['llm_calls']}** (fallbacks=`{snap['llm_fallbacks']}`, failures=`{snap['llm_failures']}`)"
        )
        if snap["llm_prompt_tokens"] or snap["llm_completion_tokens"]:
            lines.append(
                f"- Tokens: prompt=`{snap['llm_prompt_tokens']}`, completion=`{snap['llm_completion_tokens']}`"
            )
        if snap["last_llm_success_at"]:
            last_ok = format_utc_for_display(snap["last_llm_success_at"].isoformat(), tz_name)
            lines.append(f"- Last LLM OK: `{last_ok}` (`{snap['last_llm_model'] or config.ai_model}`)")
        lines.append(f"- Tool calls: ok=`{snap['tool_successes']}`, failed=`{snap['tool_failures']}`")
        if snap["last_scheduler_heartbeat"]:
            hb = format_utc_for_display(snap["last_scheduler_heartbeat"].isoformat(), tz_name)
            lines.append(f"- Scheduler heartbeat: `{hb}` (active=`{snap['scheduler_running_jobs']}`)")
        if snap["last_monitor_run"]:
            last_mon = format_utc_for_display(snap["last_monitor_run"].isoformat(), tz_name)
            lines.append(f"- Last monitor run: `{last_mon}` ({snap['last_monitor_alerts']} alert(s))")
        else:
            lines.append("- Last monitor run: `pending`")
        if snap["last_backup_at"]:
            last_bak = format_utc_for_display(snap["last_backup_at"].isoformat(), tz_name)
            age_s = snap["backup_age_seconds"]
            lines.append(f"- Last backup: `{last_bak}` (age=`{age_s}s`, fails=`{snap['consecutive_backup_failures']}`)")
        if config.has_cloud_backup_config():
            cb_status = snap["last_cloud_backup_status"]
            cb_dbs = snap["last_cloud_backup_dbs"] or "-"
            cb_size = _format_bytes(snap["last_cloud_backup_bytes"])
            cb_age = snap["cloud_backup_age_seconds"]
            age_part = f", age=`{cb_age}s`" if cb_age is not None else ""
            lines.append(
                f"- Cloud backup: `{cb_status}` (`{cb_dbs}`, `{cb_size}`{age_part}, fails=`{snap['consecutive_cloud_backup_failures']}`)"
            )
        else:
            lines.append("- Cloud backup: `off`")
        if snap["last_error"]:
            lines.append(f"- Last error: `{snap['last_error']}`")

    await send_formatted_reply(update.message, "\n".join(lines))


async def weather_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/weather"):
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    city = " ".join(context.args).strip() if context.args else ""
    if not city:
        sub = await asyncio.to_thread(memory.get_subscriber, update.effective_chat.id)
        city = sub["city"] if sub else config.default_city

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    try:
        report = await asyncio.to_thread(fetch_weather, city, include_forecast=True, forecast_days=3)
    except Exception:
        logger.exception("Failed to fetch weather for city=%s", city)
        await send_formatted_reply(
            update.message,
            f"Sorry, I couldn't fetch weather data for **{city}** right now. 😅 Please check the city name and try again!",
        )
        return

    await send_formatted_reply(update.message, f"🌤️ {report}")


async def greet_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/greet"):
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    llm_fn = context.bot_data["llm_fn"]
    chat_id = update.effective_chat.id
    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    city = sub["city"] if sub else config.default_city
    tz_name = sub["timezone"] if sub else config.default_timezone
    traits = (
        await asyncio.to_thread(memory.list_personality_traits, chat_id)
        if config.is_chat_allowed(chat_id) and await asyncio.to_thread(memory.is_monitoring_enabled, chat_id)
        else []
    )

    now = get_local_now(tz_name)
    period = get_current_period(now.hour)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    greeting = await asyncio.to_thread(
        run_greeting_flow,
        period,
        city,
        chat_id=chat_id,
        timezone=tz_name,
        now=now,
        personality_traits=traits,
        memory=memory,
        include_daily_brief=True,
        morning_gk_enabled=config.morning_gk_enabled,
        night_releases_enabled=config.night_releases_enabled,
        github_token=config.github_token,
        llm_fn=llm_fn,
    )
    await send_formatted_reply(update.message, greeting)


async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "personal memory commands"):
        return

    chat_id = update.effective_chat.id
    memory: ConversationMemory = context.bot_data["memory"]
    if context.args and len(context.args) >= 2 and context.args[0].lower() in {"delete", "forget", "rm"}:
        try:
            fact_id = int(context.args[1])
        except ValueError:
            await send_formatted_reply(update.message, "Usage: `/memory delete <id>` 😊")
            return
        deleted = await asyncio.to_thread(memory.delete_fact, chat_id, fact_id=fact_id)
        msg = f"Forgot fact **#{fact_id}**! 😊" if deleted else f"I couldn't find fact **#{fact_id}**. 😅"
        await send_formatted_reply(update.message, msg)
        return

    facts = await asyncio.to_thread(memory.list_facts, chat_id)
    if not facts:
        await send_formatted_reply(update.message, "No long-term facts saved yet! Tell me anything you'd like me to remember. 🧠😊")
        return
    lines = ["🧠 **Saved Long-Term Facts** *(survive /clear)*"]
    for f in facts:
        lines.append(f"- `#{f['id']}` **{f['key']}**: {f['value']}")
    lines.append("\n_Use `/memory delete <id>` to remove one._")
    await send_formatted_reply(update.message, "\n".join(lines))


async def notes_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "notes"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    notes = await asyncio.to_thread(memory.list_notes, update.effective_chat.id)
    if not notes:
        await send_formatted_reply(update.message, "You don't have any notes yet! Just ask me to save one. 📝😊")
        return
    lines = ["📝 **Your Notes**"] + [f"- `#{n['id']}` **{n['title']}**: {n['content']}" for n in notes]
    await send_formatted_reply(update.message, "\n".join(lines))


async def todos_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "to-dos"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    todos = await asyncio.to_thread(memory.list_todos, update.effective_chat.id, include_done=False)
    if not todos:
        await send_formatted_reply(update.message, "Your to-do list is all clear! 🎉")
        return
    lines = ["✅ **Active To-Dos**"] + [f"- `#{t['id']}` ☐ {t['task']}" for t in todos]
    await send_formatted_reply(update.message, "\n".join(lines))


async def reminders_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "reminders"):
        return
    chat_id = update.effective_chat.id
    memory: ConversationMemory = context.bot_data["memory"]
    args = context.args or []
    if len(args) >= 2 and args[0].lower() in {"delete", "del", "remove", "rm"}:
        raw_id = args[1].strip().lstrip("#")
        if not raw_id.isdigit():
            await send_formatted_reply(update.message, "Usage: `/reminders delete <id>` (for example: `/reminders delete 2`).")
            return
        reminder_id = int(raw_id)
        deleted = await asyncio.to_thread(memory.delete_reminder, chat_id, reminder_id)
        msg = f"✅ Deleted reminder `#{reminder_id}`." if deleted else f"⚠️ Reminder `#{reminder_id}` was not found."
        await send_formatted_reply(update.message, msg)
        return

    reminders = await asyncio.to_thread(memory.list_reminders, chat_id, active_only=True)
    if not reminders:
        await send_formatted_reply(update.message, "No active reminders or scheduled tasks yet! ⏰😊")
        return
    lines = ["⏰ **Active Reminders & Scheduled Tasks**"]
    for r in reminders:
        when = format_utc_for_display(r["next_run_at"], r["timezone"])
        tag = "AI task" if r["kind"] == "task" else "Reminder"
        lines.append(f"- `#{r['id']}` **[{tag} | {r['schedule_type']} `{r['schedule_value']}`]** {when} — {r['message']}")
    lines.append("\n_Tip: delete one directly with_ `/reminders delete <id>`")
    await send_formatted_reply(update.message, "\n".join(lines))


async def hooks_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "external app webhooks"):
        return
    config: BotConfig = context.bot_data["config"]
    text = await asyncio.to_thread(_describe_actions, config.webhooks_config_path)
    await send_formatted_reply(update.message, f"🔌 **Connected App Webhooks**\n\n{text}")


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat:
        return
    if not await _ensure_authorized(update, context, "/clear"):
        return
    memory: ConversationMemory = context.bot_data["memory"]
    await asyncio.to_thread(memory.clear_history, update.effective_chat.id)
    await send_formatted_reply(
        update.message,
        "I cleared our recent chat history! 🧹 Your saved city, notes, to-dos, reminders, and long-term facts are still safe. 😊",
    )


async def handle_confirmation_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data or not query.message:
        return

    if ":" not in query.data:
        await query.answer()
        return
    decision, token = query.data.split(":", 1)
    if decision not in {"confirm", "cancel"}:
        await query.answer()
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    registry: ToolRegistry = context.bot_data["registry"]
    llm_fn = context.bot_data["llm_fn"]
    chat_id = query.message.chat_id

    auth = authorize_chat(config, chat_id, action="this action")
    if not auth.allowed:
        await query.answer("Not authorized.", show_alert=True)
        await edit_formatted_message(query.message, auth.reason)
        return

    logger.info("Confirmation callback received: chat_id=%s decision=%s token=%s", chat_id, decision, token)

    try:
        pending = await asyncio.to_thread(memory.get_pending_action, token)
        if not pending or pending["chat_id"] != chat_id:
            await query.answer("Request no longer available.")
            await edit_formatted_message(query.message, "That confirmation request is no longer available. 😅")
            return

        if pending["status"] != "pending":
            await query.answer(f"Already handled ({pending['status']}).")
            await edit_formatted_message(query.message, f"Already handled ({pending['status']}). 😊")
            return

        expires_at = datetime.fromisoformat(pending["expires_at"])
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires_at:
            await asyncio.to_thread(memory.resolve_pending_action, token, "expired")
            await query.answer("Confirmation expired.")
            await edit_formatted_message(
                query.message,
                "That confirmation expired. Please ask again if you still want me to do it! ⏰",
            )
            return

        if decision == "cancel":
            await asyncio.to_thread(memory.resolve_pending_action, token, "cancelled")
            await query.answer("Cancelled.")
            await edit_formatted_message(query.message, f"Cancelled: {pending['summary']} ❌")
            return

        resolved = await asyncio.to_thread(memory.resolve_pending_action, token, "confirmed")
        if not resolved:
            await query.answer("Already handled!")
            await edit_formatted_message(query.message, "Already handled! 😊")
            return

        sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
        tz_name = sub["timezone"] if sub else config.default_timezone
        city = sub["city"] if sub else config.default_city
        ctx = ToolContext(
            chat_id=chat_id,
            memory=memory,
            config=config,
            timezone=tz_name,
            city=city,
            now=get_local_now(tz_name),
            llm_fn=llm_fn,
            depth=0,
            is_allowed=config.is_chat_allowed(chat_id),
        )
        result = await asyncio.to_thread(
            registry.execute,
            pending["tool_name"],
            pending["args"],
            ctx,
            confirmed=True,
        )
        logger.info(
            "Confirmed action executed: chat_id=%s tool=%s ok=%s output=%s",
            chat_id,
            pending["tool_name"],
            result.ok,
            result.output,
        )
        emoji = "✅" if result.ok else "⚠️"
        await query.answer(result.output[:180])
        await edit_formatted_message(query.message, f"{emoji} {result.output}")
    except Exception:
        logger.exception("Confirmation callback failed for chat_id=%s token=%s", chat_id, token)
        try:
            await query.answer("Something went wrong — please try /reminders delete <id>.", show_alert=True)
        except Exception:
            pass
        await send_formatted_reply(
            query.message,
            "⚠️ Couldn't complete that button action. You can delete directly with `/reminders delete <id>`.",
        )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not update.message.text:
        return
    if not await _ensure_authorized(update, context, "chatting with Juli"):
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    if not user_text:
        return

    memory: ConversationMemory = context.bot_data["memory"]
    config: BotConfig = context.bot_data["config"]
    registry: ToolRegistry = context.bot_data["registry"]
    llm_fn = context.bot_data["llm_fn"]
    stats: BotStats | None = context.bot_data.get("stats")

    update_id = getattr(update, "update_id", None)
    tg_msg_id = getattr(update.message, "message_id", None)
    if isinstance(update_id, int):
        already_seen = await asyncio.to_thread(memory.has_inbound_update, chat_id, update_id)
        if already_seen:
            logger.info("Skipping duplicate Telegram update_id=%s for chat_id=%s", update_id, chat_id)
            return

    if stats:
        stats.record_message()
    await asyncio.to_thread(memory.record_user_reply_for_initiative, chat_id)

    sub = await asyncio.to_thread(memory.get_subscriber, chat_id)
    tz_name = sub["timezone"] if sub else config.default_timezone
    city = sub["city"] if sub else config.default_city
    now = get_local_now(tz_name)

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    status_msg = await update.message.reply_text("Thinking... 🤔")

    loop = asyncio.get_running_loop()

    def on_status(label: str) -> None:
        asyncio.run_coroutine_threadsafe(edit_formatted_message(status_msg, label), loop)

    try:
        outcome = await asyncio.to_thread(
            run_agent_flow,
            chat_id,
            user_text,
            memory,
            config,
            registry=registry,
            timezone=tz_name,
            city=city,
            now=now,
            llm_fn=llm_fn,
            on_status=on_status,
            user_name=update.effective_user.first_name if update.effective_user else None,
            stats=stats,
            update_id=update_id if isinstance(update_id, int) else None,
            telegram_message_id=tg_msg_id if isinstance(tg_msg_id, int) else None,
        )
    except Exception as exc:
        logger.exception("Failed to generate reply for chat_id=%s", chat_id)
        if stats:
            stats.record_error(f"chat={chat_id}: {type(exc).__name__}")
        await edit_formatted_message(
            status_msg,
            "Sorry, I ran into a hiccup trying to reply. 😅 Please try again in a moment!",
        )
        return

    reply_markup = (
        _confirmation_keyboard(outcome.pending_action["token"])
        if outcome.pending_action
        else None
    )
    chunks = split_raw_text(outcome.reply)
    await edit_formatted_message(status_msg, chunks[0], reply_markup=reply_markup if len(chunks) == 1 else None)
    for idx, chunk in enumerate(chunks[1:], start=1):
        markup = reply_markup if idx == len(chunks) - 1 else None
        await send_formatted_reply(update.message, chunk, reply_markup=markup)

    # Fire-and-forget silent batch check (runs only if >= ANALYSIS_BATCH_SIZE unanalyzed messages).
    if config.is_chat_allowed(chat_id):
        asyncio.create_task(
            asyncio.to_thread(analyze_chat_silently, memory, chat_id, config, llm_fn=context.bot_data.get("background_llm_fn") or llm_fn)
        )
