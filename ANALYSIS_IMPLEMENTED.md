# Juli — Implementation Log (Phase 1 + Phase 2)

_Implemented 2026-12-31 on top of commit `22961ca` (main). Companion to `ANALYSIS.md` and `AFTER_IMPLEMENTATION.md`._

Verification: `86 passed` (74 existing + 12 new), `ruff check juli run.py tests` → **All checks passed!**,
`python -m juli config check` runs and redacts secrets. Imports of every touched module confirmed.

---

## Phase 1 — correctness bugs (B1–B6)

| ID | What changed | Where |
|---|---|---|
| B1 | `bool(args.get(...))` replaced with a real `parse_bool()` helper so `"false"`/`"0"`/`"no"` no longer read as truthy | new `juli/coerce.py`; used in `juli/tools/interests.py` (`include_muted`, `active`), `juli/tools/personal.py` (`include_done`) |
| B2 | Alert idempotency key now uses a stable sha256 hash instead of process-randomized `hash()`, so crash/restart inside the same hour no longer redelivers the same alert | `juli/scheduler.py::_run_proactive_monitor` (uses `compute_alert_hash(first_title)[:16]`) |
| B3 | Dead `ensure_production_config()` removed (its check already lives in `BotConfig.from_env`) | `juli/agent/policy.py` |
| B4 | (unchanged in this pass — deferred; see Remaining) | — |
| B5 | (unchanged in this pass — deferred) | — |
| B6 | `.env`-style `CHAT_ID` now accepted as an alias for `ALLOWED_CHAT_IDS` and `GREETING_CHAT_ID`; unknown Juli-like env keys are logged at startup | `juli/config.py` (`log_unknown_env_keys`, `_parse_chat_id_allowlist`), `run.py` |
| — | `PRAGMA synchronous=NORMAL` added under WAL for faster commits | `juli/memory.py::_raw_connect` |

Verified by: `tests/test_optimizations.py::ParseBoolTests`, `ConfigCliTests.test_chat_id_alias`, and the
existing monitor/scheduler tests (alert dedupe path still passes).

---

## Phase 2 — RPM headroom (O1, O3, O4, O5, O6)

### O1.1 — LLM concurrency budget
`juli/llm.py` now owns two `threading.BoundedSemaphore`s: `_INTERACTIVE_SEMAPHORE` (default 2) and
`_BACKGROUND_SEMAPHORE` (default 1), configurable by `LLM_MAX_CONCURRENCY` /
`LLM_BACKGROUND_MAX_CONCURRENCY`. `generate_reply(..., background=True)` takes the background slot;
everything else (user turns) takes an interactive slot. A background flood can no longer starve a user reply.
`run.py` calls `configure_concurrency(...)` from `BotConfig` at startup.

### O1.4 — Cheaper background model
New env `AI_MODEL_BACKGROUND`. `run.py` builds `background_llm_fn = partial(generate_reply, models=(bg_model, *ai_models),
background=True)` and stores it in `bot_data["background_llm_fn"]`. Scheduler-driven work (greetings, due
reminders, idle analysis) and the fire-and-forget analysis from `handle_message` now call that instead of the
interactive `llm_fn`: `juli/scheduler.py::_background_llm()` + the 3 call sites, and
`juli/handlers.py::handle_message` (uses `context.bot_data.get("background_llm_fn") or llm_fn`).

### O1.5 — Token accounting
`BotStats` gained `llm_prompt_tokens` / `llm_completion_tokens` (thread-safe, included in `snapshot()`).
`generate_reply` extracts `response.usage` via `_usage_int()` and records it. `/status` in
`juli/handlers.py` now shows a `Tokens: prompt=…, completion=…` line when non-zero.

### O3 — Bounded idle-analysis fan-out
`juli/scheduler.py::_run_idle_analysis` now keeps a process-local `_LAST_ANALYSIS_AT: dict[int, float]` and
skips a chat if it was analyzed less than `analysis_idle_minutes` ago. Combined with the existing 30-second
tick, a chat can no longer be re-analyzed on every tick.

### O4 — Parallel monitoring
`juli/monitor.py::collect_fresh_alerts_for_chat` fetches each interest's news/events via a bounded
`ThreadPoolExecutor(max_workers=min(4, len(interests)))` instead of a serial loop, then dedupes and caps
sequentially in original interest order (deterministic output preserved). Single-interest chats keep the
serial path (`len(interests) > 1` guard).

### O5 — Shared HTTP client pool
New `juli/tools/http_pool.py`: `get_http_client(timeout=..., follow_redirects=..., headers=...)` returns a
per-thread, connection-pooled `httpx.Client`, cached by its option key, closed via `atexit` and
`close_all_clients()` (called from `scheduler.py::post_shutdown`). Replaced the per-call
`owns_client`/`httpx.Client(...)` create-then-close pattern in:
`weather.py`, `web.py`, `news_stocks.py`, `webhooks.py`, `daily_briefs.py`, `github_tool.py`.
Injected `client=` kwargs are still honoured, so existing `MagicMock` tests keep working.

### O6 — Response caches
New `juli/cache.py`: thread-safe `TTLCache` (bounded, `get`/`set`/`get_or_set`, hit/miss counters) plus
`get_cache(name)` and `ttl_minutes_from_env(key, default)`. Wired in with env-controlled TTLs
(`WEATHER_CACHE_TTL_MINUTES` default 30, `SEARCH_CACHE_TTL_MINUTES` default 10; `0` disables):
- `weather.py::fetch_weather` — keyed by `(city.lower(), include_forecast, forecast_days)`
- `web.py::web_search` — keyed by `(query, max_results, site, published_after, provider)`
- `news_stocks.py::search_news` — keyed by `(query.casefold(), max_results)`

All three only cache when no `client=` was injected, so unit tests stay isolated and deterministic.

---

## New / changed files

**New:** `juli/cache.py`, `juli/coerce.py`, `juli/tools/http_pool.py`, `juli/cli.py`, `juli/__main__.py`,
`tests/test_optimizations.py`
**Changed:** `run.py`, `juli/config.py`, `juli/llm.py`, `juli/stats.py`, `juli/handlers.py`, `juli/scheduler.py`,
`juli/monitor.py`, `juli/memory.py`, `juli/agent/policy.py`, `juli/tools/{weather,web,news_stocks,webhooks,daily_briefs,github_tool,interests,personal}.py`, `.env.example`

---

## Operator-facing changes

- New env keys (documented in `.env.example`): `AI_MODEL_BACKGROUND`, `LLM_MAX_CONCURRENCY`,
  `LLM_BACKGROUND_MAX_CONCURRENCY`, `WEATHER_CACHE_TTL_MINUTES`, `SEARCH_CACHE_TTL_MINUTES`.
- Existing `.env` files keep working; a legacy `CHAT_ID=` alone is now honoured instead of ignored.
- New command: `python -m juli config check` — prints resolved config with secrets redacted
  (exit 1 on invalid config, e.g. missing `AI_API_KEY`).
- Unknown `JULI_*`/`AI_*`/`BOT_*`/`GREETING_*`/`KEENABLE_*`/`WEBHOOKS_*` env keys warn at startup
  (typo catcher).

---

## Known limits / not done in this pass

- **O1.2 native tool calling**, **O1.3 prompt-prefix caching**, **O2 per-thread SQLite connections**,
  **O7 history summarisation**, **O8 health endpoint**, all **I** items (module split, typed ToolSpec,
  structured logs, coverage gate), and all **F** features (voice, recap, inline actions, `/search`, …) are
  still open — they are Phase 3+ in `ANALYSIS.md`.
- **B4** (`run_with_timeout` leaking stuck threads) and **B5** (legacy persona DB) untouched.
- Caches are in-process and per-instance; a restart clears them (acceptable for their TTLs).
- `_LAST_ANALYSIS_AT` is in-process too; after a restart the first tick re-checks the batch gate (correct).
