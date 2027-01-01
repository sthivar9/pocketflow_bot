from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx

from juli.config import BotConfig
from juli.tools.http_pool import get_http_client
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout
from juli.tools.web import is_safe_url

ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: str) -> tuple[str, list[str]]:
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        val = os.getenv(var_name)
        if not val:
            missing.append(var_name)
            return ""
        return val

    return ENV_VAR_PATTERN.sub(_replace, value), missing


def load_webhooks_config(path: str | Path | None = None) -> dict[str, dict]:
    """Load named automation webhook actions from webhooks.json."""
    config_path = Path(path or os.getenv("WEBHOOKS_CONFIG_PATH") or "webhooks.json")
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    actions = data.get("actions")
    return actions if isinstance(actions, dict) else {}


def _describe_actions(config_path: str | Path | None) -> str:
    actions = load_webhooks_config(config_path)
    if not actions:
        return (
            "No external app webhooks configured yet. "
            "Copy webhooks.example.json to webhooks.json and set your n8n/Make/Zapier URLs & env vars."
        )
    lines: list[str] = []
    for name, spec in actions.items():
        raw_url = str(spec.get("url") or "")
        _, missing_url = _expand_env(raw_url)
        headers = spec.get("headers") or {}
        missing_hdrs: list[str] = []
        for hval in headers.values():
            _, m = _expand_env(str(hval))
            missing_hdrs.extend(m)
        missing = list(dict.fromkeys([*missing_url, *missing_hdrs]))
        status = f"missing env: {', '.join(missing)}" if missing else "ready"
        desc = spec.get("description") or "External webhook action"
        params = spec.get("parameters") or {}
        lines.append(f"- {name} [{status}]: {desc} | params: {params}")
    return "\n".join(lines)


def trigger_webhook(
    action_name: str,
    payload: dict,
    *,
    config_path: str | Path | None = None,
    allow_local: bool = False,
    client: httpx.Client | None = None,
    timeout: httpx.Timeout | float | None = None,
) -> str:
    actions = load_webhooks_config(config_path)
    spec = actions.get(action_name)
    if not spec:
        raise ValueError(f"Unknown external action {action_name!r}.")

    raw_url = str(spec.get("url") or "").strip()
    url, missing_url = _expand_env(raw_url)
    if missing_url:
        raise ValueError(f"Missing env var(s) for {action_name!r}: {', '.join(missing_url)}")

    ok, reason = is_safe_url(url, allow_local=allow_local)
    if not ok:
        raise ValueError(f"Webhook URL rejected: {reason}")

    headers: dict[str, str] = {"Content-Type": "application/json"}
    for hk, hv in (spec.get("headers") or {}).items():
        expanded, missing_h = _expand_env(str(hv))
        if missing_h:
            raise ValueError(f"Missing env var(s) for header {hk!r}: {', '.join(missing_h)}")
        headers[str(hk)] = expanded

    method = str(spec.get("method") or "POST").upper()
    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=12.0)
    active_client = client or get_http_client(timeout=active_timeout, follow_redirects=False)
    try:
        from urllib.parse import urljoin

        current_url = url
        resp = None
        for _ in range(4):
            ok, reason = is_safe_url(current_url, allow_local=allow_local)
            if not ok:
                raise ValueError(f"Webhook URL rejected: {reason}")
            resp = active_client.request(method, current_url, json=payload, headers=headers)
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location")
                if not location:
                    raise ValueError("Webhook redirect missing Location header.")
                current_url = urljoin(current_url, location)
                if resp.status_code == 303:
                    method = "GET"
                continue
            resp.raise_for_status()
            break
        else:
            raise ValueError("Webhook exceeded maximum redirect limit.")
        assert resp is not None
        snippet = resp.text.strip()[:300]
        return f"Triggered '{action_name}' successfully (HTTP {resp.status_code}). {snippet}".strip()
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def _handle_list_actions(ctx: ToolContext, _args: dict) -> ToolResult:
    return ToolResult(ok=True, output=_describe_actions(ctx.config.webhooks_config_path))


def _handle_trigger_action(ctx: ToolContext, args: dict) -> ToolResult:
    action_name = str(args.get("action") or "").strip()
    payload = args.get("payload") if isinstance(args.get("payload"), dict) else {}
    if not action_name:
        return ToolResult(ok=False, output="Missing required parameter 'action'.")
    result = trigger_webhook(
        action_name,
        payload,
        config_path=ctx.config.webhooks_config_path,
        allow_local=ctx.config.allow_local_webhooks,
    )
    return ToolResult(ok=True, output=result)


def _webhook_summary(_ctx: ToolContext, args: dict) -> str:
    action_name = str(args.get("action") or "unknown")
    payload = args.get("payload") if isinstance(args.get("payload"), dict) else {}
    return f"Trigger external app action '{action_name}' with:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"


def register_webhook_tools(registry: ToolRegistry, config: BotConfig | None = None) -> None:
    _ = config
    registry.register(
        ToolSpec(
            name="list_external_actions",
            description="List configured external app actions (e.g. Twitter/X, WhatsApp, email via n8n/Make/Zapier webhooks).",
            parameters={},
            handler=_handle_list_actions,
            status_label="🔌 Checking connected apps...",
            restricted=True,
        )
    )
    registry.register(
        ToolSpec(
            name="trigger_external_action",
            description="Trigger a named automation webhook from webhooks.json (e.g. post_tweet, send_whatsapp, send_email).",
            parameters={"action": "string (required)", "payload": "object (required - JSON parameters for the webhook)"},
            handler=_handle_trigger_action,
            status_label="🚀 Sending to external app...",
            requires_confirmation=True,
            restricted=True,
            allow_in_background=False,
            summary_fn=_webhook_summary,
        )
    )
