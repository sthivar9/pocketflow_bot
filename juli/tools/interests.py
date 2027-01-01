from __future__ import annotations

from juli.coerce import parse_bool
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec


def _handle_list_interests(ctx: ToolContext, args: dict) -> ToolResult:
    include_muted = parse_bool(args.get("include_muted"), False)
    interests = ctx.memory.list_interests(ctx.chat_id, active_only=not include_muted)
    traits = ctx.memory.list_personality_traits(ctx.chat_id)

    sections: list[str] = []
    if interests:
        lines = [
            f"#{i['id']} [{i['category']}] {i['name']} ({'active' if i['active'] else 'muted'})"
            for i in interests
        ]
        sections.append("Tracked interests/topics/places/events:\n" + "\n".join(lines))
    else:
        sections.append("No interests/topics tracked yet.")

    if traits:
        t_lines = [f"- {t['trait']}: {t['detail']}" if t.get("detail") else f"- {t['trait']}" for t in traits]
        sections.append("Noticed style/personality traits:\n" + "\n".join(t_lines))

    return ToolResult(ok=True, output="\n\n".join(sections))


def _handle_mute_interest(ctx: ToolContext, args: dict) -> ToolResult:
    interest_id = int(args["interest_id"]) if args.get("interest_id") is not None else None
    name = str(args["name"]).strip() if args.get("name") else None
    active = parse_bool(args.get("active"), False)
    updated = ctx.memory.set_interest_active(ctx.chat_id, interest_id=interest_id, name=name, active=active)
    target = f"#{interest_id}" if interest_id is not None else str(name)
    state_word = "resumed" if active else "muted"
    return ToolResult(
        ok=updated,
        output=f"Topic {target} {state_word}." if updated else f"Could not find topic {target}.",
    )


def _handle_delete_interest(ctx: ToolContext, args: dict) -> ToolResult:
    interest_id = int(args["interest_id"])
    deleted = ctx.memory.delete_interest(ctx.chat_id, interest_id)
    return ToolResult(
        ok=deleted,
        output=f"Removed tracked interest #{interest_id}." if deleted else f"Interest #{interest_id} was not found.",
    )


def register_interest_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="list_interests",
            description="View interests, topics, places, events, and personality traits Juli has quietly noticed (only call when the user asks).",
            parameters={"include_muted": "bool (optional, default false)"},
            handler=_handle_list_interests,
            status_label="💭 Checking what I've noticed...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="set_interest_monitoring",
            description="Pause/mute or resume proactive alerts for a topic, place, or event when the user asks (e.g. 'stop tracking cricket').",
            parameters={"interest_id": "int (optional)", "name": "string (optional)", "active": "bool (required - false to mute, true to resume)"},
            handler=_handle_mute_interest,
            status_label="🔕 Updating alert preferences...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_interest",
            description="Permanently delete a tracked interest/topic/place/event by ID.",
            parameters={"interest_id": "int (required)"},
            handler=_handle_delete_interest,
            status_label="🗑️ Removing tracked interest...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=lambda _c, a: f"Permanently delete tracked interest #{a.get('interest_id')}?",
        )
    )
