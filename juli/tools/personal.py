from __future__ import annotations

from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec


def _handle_save_note(ctx: ToolContext, args: dict) -> ToolResult:
    title = str(args.get("title") or "Note").strip()
    content = str(args.get("content") or "").strip()
    if not content:
        return ToolResult(ok=False, output="Missing required parameter 'content'.")
    note_id = ctx.memory.add_note(ctx.chat_id, title, content)
    return ToolResult(ok=True, output=f"Saved note #{note_id}: {title}")


def _handle_list_notes(ctx: ToolContext, _args: dict) -> ToolResult:
    notes = ctx.memory.list_notes(ctx.chat_id)
    if not notes:
        return ToolResult(ok=True, output="You don't have any saved notes yet.")
    lines = [f"#{n['id']} {n['title']}: {n['content']}" for n in notes]
    return ToolResult(ok=True, output="\n".join(lines))


def _parse_id(raw: object) -> int | None:
    cleaned = str(raw if raw is not None else "").strip().lstrip("#")
    return int(cleaned) if cleaned.isdigit() else None


def _handle_delete_note(ctx: ToolContext, args: dict) -> ToolResult:
    note_id = _parse_id(args.get("note_id"))
    if note_id is None:
        return ToolResult(ok=False, output=f"Invalid note ID: {args.get('note_id')!r}.")
    deleted = ctx.memory.delete_note(ctx.chat_id, note_id)
    return ToolResult(
        ok=deleted,
        output=f"Deleted note #{note_id}." if deleted else f"Note #{note_id} was not found.",
    )


def _handle_add_todo(ctx: ToolContext, args: dict) -> ToolResult:
    task = str(args.get("task") or "").strip()
    if not task:
        return ToolResult(ok=False, output="Missing required parameter 'task'.")
    todo_id = ctx.memory.add_todo(ctx.chat_id, task)
    return ToolResult(ok=True, output=f"Added to-do #{todo_id}: {task}")


def _handle_list_todos(ctx: ToolContext, args: dict) -> ToolResult:
    include_done = bool(args.get("include_done", False))
    todos = ctx.memory.list_todos(ctx.chat_id, include_done=include_done)
    if not todos:
        return ToolResult(ok=True, output="Your to-do list is empty!")
    lines = [f"#{t['id']} [{'x' if t['done'] else ' '}] {t['task']}" for t in todos]
    return ToolResult(ok=True, output="\n".join(lines))


def _handle_complete_todo(ctx: ToolContext, args: dict) -> ToolResult:
    todo_id = _parse_id(args.get("todo_id"))
    if todo_id is None:
        return ToolResult(ok=False, output=f"Invalid to-do ID: {args.get('todo_id')!r}.")
    done = ctx.memory.complete_todo(ctx.chat_id, todo_id)
    return ToolResult(
        ok=done,
        output=f"Marked to-do #{todo_id} as done!" if done else f"To-do #{todo_id} was not found.",
    )


def _handle_delete_todo(ctx: ToolContext, args: dict) -> ToolResult:
    todo_id = _parse_id(args.get("todo_id"))
    if todo_id is None:
        return ToolResult(ok=False, output=f"Invalid to-do ID: {args.get('todo_id')!r}.")
    deleted = ctx.memory.delete_todo(ctx.chat_id, todo_id)
    return ToolResult(
        ok=deleted,
        output=f"Deleted to-do #{todo_id}." if deleted else f"To-do #{todo_id} was not found.",
    )


def _handle_save_fact(ctx: ToolContext, args: dict) -> ToolResult:
    key = str(args.get("key") or "").strip()
    value = str(args.get("value") or "").strip()
    if not key or not value:
        return ToolResult(ok=False, output="Both 'key' and 'value' are required.")
    fact = ctx.memory.upsert_fact(ctx.chat_id, key, value)
    if key.lower() == "city":
        sub = ctx.memory.upsert_subscriber(ctx.chat_id, city=value)
        return ToolResult(
            ok=True,
            output=f"Remembered {fact['key']} = {fact['value']} (#{fact['id']}) and updated your system city to {sub['city']}.",
        )
    return ToolResult(ok=True, output=f"Remembered {fact['key']} = {fact['value']} (#{fact['id']}).")


def _handle_list_facts(ctx: ToolContext, _args: dict) -> ToolResult:
    facts = ctx.memory.list_facts(ctx.chat_id)
    if not facts:
        return ToolResult(ok=True, output="No long-term facts saved yet.")
    lines = [f"#{f['id']} {f['key']}: {f['value']}" for f in facts]
    return ToolResult(ok=True, output="\n".join(lines))


def _handle_delete_fact(ctx: ToolContext, args: dict) -> ToolResult:
    fact_id = _parse_id(args.get("fact_id")) if args.get("fact_id") is not None else None
    key = str(args["key"]).strip() if args.get("key") else None
    if fact_id is None and not key:
        return ToolResult(ok=False, output="Provide a valid 'fact_id' or 'key' to delete.")
    deleted = ctx.memory.delete_fact(ctx.chat_id, fact_id=fact_id, key=key)
    target = f"#{fact_id}" if fact_id is not None else str(key)
    return ToolResult(
        ok=deleted,
        output=f"Forgot fact {target}." if deleted else f"Fact {target} was not found.",
    )


def _handle_search_history(ctx: ToolContext, args: dict) -> ToolResult:
    query = str(args.get("query") or "").strip()
    date_prefix = str(args.get("date") or "").strip()
    if not query and not date_prefix:
        return ToolResult(ok=False, output="Provide 'query' (keyword) and/or 'date' (YYYY-MM-DD).")

    raw_limit = args.get("limit", 10)
    try:
        limit = max(1, min(int(raw_limit), 25))
    except (TypeError, ValueError):
        limit = 10

    matches = ctx.memory.search_messages(
        ctx.chat_id,
        query,
        date_prefix=date_prefix or None,
        limit=limit,
    )
    if not matches:
        return ToolResult(ok=True, output="No matching messages found in past conversation history.")

    lines: list[str] = []
    for msg in matches:
        ts = msg.get("created_at", "")
        snippet = " ".join(msg.get("content", "").split())
        if len(snippet) > 400:
            snippet = snippet[:397].rstrip() + "..."
        lines.append(f"[{ts}] {msg.get('role', 'user')}: {snippet}")
    return ToolResult(ok=True, output="\n".join(lines))


def register_personal_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="save_note",
            description="Save a personal note in SQLite.",
            parameters={"title": "string (required)", "content": "string (required)"},
            handler=_handle_save_note,
            status_label="📝 Saving note...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="list_notes",
            description="List saved personal notes.",
            parameters={},
            handler=_handle_list_notes,
            status_label="📒 Checking notes...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_note",
            description="Delete a saved note by ID.",
            parameters={"note_id": "int (required)"},
            handler=_handle_delete_note,
            status_label="🗑️ Deleting note...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=lambda _c, a: f"Delete note #{a.get('note_id')}?",
        )
    )
    registry.register(
        ToolSpec(
            name="add_todo",
            description="Add a task to the user's to-do list.",
            parameters={"task": "string (required)"},
            handler=_handle_add_todo,
            status_label="✅ Adding to-do...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="list_todos",
            description="List the user's to-do items.",
            parameters={"include_done": "bool (optional, default false)"},
            handler=_handle_list_todos,
            status_label="📋 Checking to-dos...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="complete_todo",
            description="Mark a to-do item as completed by ID.",
            parameters={"todo_id": "int (required)"},
            handler=_handle_complete_todo,
            status_label="🎉 Completing to-do...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_todo",
            description="Delete a to-do item by ID.",
            parameters={"todo_id": "int (required)"},
            handler=_handle_delete_todo,
            status_label="🗑️ Deleting to-do...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=lambda _c, a: f"Delete to-do #{a.get('todo_id')}?",
        )
    )
    registry.register(
        ToolSpec(
            name="save_fact",
            description="Save a long-term fact about the user (survives /clear), e.g. birthday, favorite food, name, goals.",
            parameters={"key": "string (required)", "value": "string (required)"},
            handler=_handle_save_fact,
            status_label="🧠 Saving to memory...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="list_facts",
            description="List saved long-term facts about the user.",
            parameters={},
            handler=_handle_list_facts,
            status_label="🧠 Checking memory...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_fact",
            description="Forget a saved long-term fact by fact_id or key.",
            parameters={"fact_id": "int (optional)", "key": "string (optional)"},
            handler=_handle_delete_fact,
            status_label="🗑️ Removing from memory...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=lambda _c, a: f"Forget saved fact {a.get('key') or ('#' + str(a.get('fact_id')))}?",
        )
    )
    registry.register(
        ToolSpec(
            name="search_history",
            description=(
                "Search older conversation messages stored in SQLite by keyword and/or date (YYYY-MM-DD). "
                "Use this whenever the user asks about something discussed earlier that is not in the recent chat window."
            ),
            parameters={
                "query": "string (optional keyword to search)",
                "date": "string (optional YYYY-MM-DD UTC date filter)",
                "limit": "int (optional, default 10, max 25)",
            },
            handler=_handle_search_history,
            status_label="🔎 Searching past chats...",
            restricted=True,
        )
    )
