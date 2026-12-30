from __future__ import annotations

from juli.time_utils import compute_next_run, format_utc_for_display
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec


def _handle_create_reminder(ctx: ToolContext, args: dict) -> ToolResult:
    message = str(args.get("message") or "").strip()
    schedule_type = str(args.get("schedule_type") or "once").strip().lower()
    schedule_value = str(args.get("schedule_value") or "").strip()
    kind = str(args.get("kind") or "plain").strip().lower()
    if kind not in {"plain", "task"}:
        kind = "plain"

    if not message or not schedule_value:
        return ToolResult(
            ok=False,
            output="Both 'message' and 'schedule_value' are required.",
        )

    next_utc = compute_next_run(schedule_type, schedule_value, ctx.timezone, after=ctx.now)
    if next_utc is None:
        return ToolResult(ok=False, output="Could not compute next run time.")

    reminder_id = ctx.memory.add_reminder(
        ctx.chat_id,
        message=message,
        schedule_type=schedule_type,
        schedule_value=schedule_value,
        next_run_at=next_utc.isoformat(),
        kind=kind,
        tz_name=ctx.timezone,
    )
    display_time = format_utc_for_display(next_utc.isoformat(), ctx.timezone)
    kind_label = "AI task" if kind == "task" else "Reminder"
    return ToolResult(
        ok=True,
        output=(
            f"Scheduled {kind_label} #{reminder_id} ({schedule_type}: {schedule_value}): "
            f"'{message}'. Next run: {display_time}."
        ),
    )


def _handle_list_reminders(ctx: ToolContext, _args: dict) -> ToolResult:
    reminders = ctx.memory.list_reminders(ctx.chat_id, active_only=True)
    if not reminders:
        return ToolResult(ok=True, output="You have no active reminders or scheduled tasks.")
    lines = []
    for r in reminders:
        when = format_utc_for_display(r["next_run_at"], r["timezone"])
        tag = "AI task" if r["kind"] == "task" else "Reminder"
        lines.append(f"#{r['id']} [{tag} | {r['schedule_type']} {r['schedule_value']}] Next: {when} — {r['message']}")
    return ToolResult(ok=True, output="\n".join(lines))


def _handle_delete_reminder(ctx: ToolContext, args: dict) -> ToolResult:
    raw_id = str(args.get("reminder_id", "")).strip().lstrip("#")
    try:
        reminder_id = int(raw_id)
    except ValueError:
        return ToolResult(ok=False, output=f"Invalid reminder ID: {args.get('reminder_id')!r}.")
    deleted = ctx.memory.delete_reminder(ctx.chat_id, reminder_id)
    return ToolResult(
        ok=deleted,
        output=f"Deleted reminder #{reminder_id}." if deleted else f"Reminder #{reminder_id} was not found.",
    )


def register_reminder_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="create_reminder",
            description=(
                "Schedule a one-time, recurring, or cron reminder or AI/tool task in the user's timezone (IST). "
                "schedule_type values: 'once' (ISO datetime e.g. '2026-12-25T19:00:00'), "
                "'daily' ('HH:MM'), 'weekdays' ('HH:MM'), 'weekly' ('MON 09:00'), or 'cron' (5-field e.g. '0 9 * * 1-5'). "
                "kind: 'plain' (send reminder text) or 'task' (run Juli's agent/tools when fired, e.g. fetch stock + news)."
            ),
            parameters={
                "message": "string (required - reminder text or task prompt)",
                "schedule_type": "once|daily|weekdays|weekly|cron (required)",
                "schedule_value": "string (required)",
                "kind": "plain|task (optional, default 'plain')",
            },
            handler=_handle_create_reminder,
            status_label="⏰ Setting schedule...",
            restricted=True,
            allow_in_background=False,
        )
    )
    registry.register(
        ToolSpec(
            name="list_reminders",
            description="List active reminders and scheduled AI/cron tasks.",
            parameters={},
            handler=_handle_list_reminders,
            status_label="⏰ Checking reminders...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_reminder",
            description="Delete a reminder or scheduled task by ID.",
            parameters={"reminder_id": "int (required)"},
            handler=_handle_delete_reminder,
            status_label="🗑️ Deleting reminder...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=lambda _c, a: f"Delete reminder/task #{str(a.get('reminder_id', '')).strip().lstrip('#')}?",
        )
    )
