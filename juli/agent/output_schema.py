from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from juli.tools.registry import ToolContext, ToolRegistry, ToolSpec

FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedTurn:
    kind: Literal["final", "tool", "invalid"]
    thought: str = ""
    final: str = ""
    action: str = ""
    args: dict[str, Any] | None = None
    error: str = ""
    error_code: str = ""


def extract_json_object(raw_text: str) -> dict | None:
    """Leniently extract the first valid JSON object from an LLM response."""
    if not raw_text:
        return None
    text = raw_text.strip()

    candidates: list[str] = [text]
    for match in FENCE_PATTERN.finditer(text):
        candidates.insert(0, match.group(1).strip())

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        idx = 0
        while idx < len(candidate):
            brace = candidate.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end = decoder.raw_decode(candidate, brace)
                if isinstance(obj, dict):
                    return obj
                idx = end
            except Exception:
                idx = brace + 1
    return None


def _is_param_required(desc: str) -> bool:
    low = desc.lower()
    if "optional" in low:
        return False
    return "required" in low


def _expected_type_ok(value: Any, desc: str) -> bool:
    low = desc.lower()
    if value is None:
        return False
    if low.startswith("int") or "(int" in low:
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, str) and value.strip().lstrip("#-").isdigit():
            return True
        return False
    if low.startswith("dict") or low.startswith("object") or "json object" in low:
        return isinstance(value, dict)
    if low.startswith("bool"):
        return isinstance(value, bool) or (
            isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0", "yes", "no"}
        )
    if low.startswith("list") or low.startswith("array"):
        return isinstance(value, list)
    return True


def validate_tool_args(spec: ToolSpec, args: dict[str, Any]) -> tuple[bool, str]:
    """Validate tool arguments against the declared ToolSpec parameters."""
    if not isinstance(args, dict):
        return False, "Tool 'args' must be a JSON object."

    for param_name, desc in spec.parameters.items():
        if _is_param_required(desc):
            if param_name not in args or args[param_name] is None or (
                isinstance(args[param_name], str) and not args[param_name].strip()
            ):
                return False, f"Missing required parameter {param_name!r} for tool {spec.name!r}."
        if param_name in args and args[param_name] is not None:
            if not _expected_type_ok(args[param_name], desc):
                return False, f"Invalid value for parameter {param_name!r} in tool {spec.name!r} (expected {desc})."

    return True, ""


def validate_agent_output(
    raw_text: str,
    registry: ToolRegistry | None = None,
    ctx: ToolContext | None = None,
) -> ParsedTurn:
    """Validate LLM output against Juli's strict JSON action/final schema."""
    obj = extract_json_object(raw_text)
    if not obj:
        return ParsedTurn(kind="invalid", error="Output did not contain a valid JSON object.", error_code="INVALID_JSON")

    thought = str(obj.get("thought") or "")[:300]

    if "final" in obj and isinstance(obj["final"], str) and obj["final"].strip():
        return ParsedTurn(kind="final", thought=thought, final=obj["final"].strip())

    if "action" in obj and isinstance(obj["action"], str) and obj["action"].strip():
        action = obj["action"].strip()
        if action.lower() == "final" and isinstance(obj.get("answer"), str) and obj["answer"].strip():
            return ParsedTurn(kind="final", thought=thought, final=obj["answer"].strip())

        raw_args = obj.get("args")
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return ParsedTurn(
                kind="invalid",
                thought=thought,
                error="Field 'args' must be a JSON object.",
                error_code="INVALID_ARGS",
            )

        if registry is not None:
            spec = registry.get(action)
            if spec is None:
                return ParsedTurn(
                    kind="invalid",
                    thought=thought,
                    action=action,
                    args=args,
                    error=f"Unknown tool {action!r}.",
                    error_code="UNKNOWN_TOOL",
                )
            if ctx is not None:
                if spec.restricted and not ctx.is_allowed:
                    return ParsedTurn(
                        kind="invalid",
                        thought=thought,
                        action=action,
                        args=args,
                        error=f"Tool {action!r} is restricted for this chat.",
                        error_code="POLICY_REJECTED",
                    )
                if ctx.depth > 0 and not spec.allow_in_background:
                    return ParsedTurn(
                        kind="invalid",
                        thought=thought,
                        action=action,
                        args=args,
                        error=f"Tool {action!r} cannot run in background tasks.",
                        error_code="POLICY_REJECTED",
                    )
            ok, reason = validate_tool_args(spec, args)
            if not ok:
                return ParsedTurn(
                    kind="invalid",
                    thought=thought,
                    action=action,
                    args=args,
                    error=reason,
                    error_code="INVALID_ARGS",
                )

        return ParsedTurn(kind="tool", thought=thought, action=action, args=args)

    return ParsedTurn(
        kind="invalid",
        thought=thought,
        error="JSON must include either non-empty 'final' or 'action'.",
        error_code="INVALID_SCHEMA",
    )
