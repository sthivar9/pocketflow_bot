# Juli — Analysis: Improvements, Feature Ideas, Optimizations

_Analysis date: 2026-12-30 · Commit: `22961ca` (main) · Analysis only — nothing implemented._

Status (2026-12-31): Phase 1 (bugs B1–B6) and Phase 2 (RPM headroom: O1.1, O1.4, O1.5, O3, O4, O5, O6) are
implemented — see `ANALYSIS_IMPLEMENTED.md` for what shipped, file by file.

Scope: full repo review (`juli/` package, `run.py`, scheduler, memory, tools, deploy, tests, CI).

---

## 1. Project snapshot

| Area | State |
|---|---|
| Runtime | PTB 21 (polling, `concurrent_updates=True` since `22961ca`), OpenAI-compatible LLM via `llm.py`, PocketFlow `Flow`/`Node` agent loop |
| Storage | SQLite WAL, schema v3, 17 tables, online backups, retention pruning, WAL checkpoint on shutdown |
| Reliability | Outbox w/ idempotency keys, scheduler leases (`claim_scheduler_job`), update_id dedupe, model fallback + 429 backoff, turn/tool budgets |
| Proactivity | Greetings, reminders (plain + AI tasks), interest monitor, quiet hours, initiative (`/nudge`) with caps/gap/unanswered |
| Safety | Chat allowlist, SSRF guard (`is_safe_url`), untrusted-content fencing, secret redaction, confirmation buttons w/ TTL |
| Tests/CI | 74 tests, ruff + pytest in CI, Docker + systemd deploy |

Solid foundation. The gaps below are where effort pays off.

---

## 2. Bugs & latent defects (fix first)

### B1 — `bool(args.get(...))` is always truthy (3 places)
`juli/tools/interests.py:7,31`, `juli/tools/personal.py:41`. The LLM emits JSON booleans *or* strings (`"false"`, `"0"`). `bool("false")` → `True`, so `include_done: "false"` silently returns done items, `active: "false"` re-enables a muted interest.
**Fix:** central `parse_bool(value, default)` used by all tools; `_expected_type_ok` already accepts those strings, so handlers must match.

### B2 — Alert outbox idempotency key uses Python's `hash()` (randomized per process)
`juli/scheduler.py:412`: `outbox:alert:{chat_id}:{stamp}:{hash(first_title) & 0xFFFFFFFF}`.
`PYTHONHASHSEED` is random by default → after a restart, the same alert recomputes a different key, so an alert that was *already sent* can be re-delivered after a crash/restart within the same hour.
**Fix:** reuse `compute_alert_hash()` (sha256) already in `monitor.py`.

### B3 — `ensure_production_config()` is dead code
Defined in `juli/agent/policy.py`, never called; the check is duplicated inline in `config.py:251`. Harmless but confusing — pick one.

### B4 — `run_with_timeout` leaks the stuck thread's resources
`agent/limits.py`: `executor.shutdown(wait=False)` lets the timed-out thread keep running (intended), but it's never bounded — repeated tool timeouts accumulate orphan threads holding DB connections/HTTP clients. With `concurrent_updates=True` this is now more reachable.
**Fix:** shared, bounded `ThreadPoolExecutor` for tools instead of one executor per call.

### B5 — Persona legacy DB still initialized when unused
`persona.py` `DB_PATH`/`_connect()` still exist; `run.py` migrates legacy DB at startup even when `JULI_PERSONA=off`. Minor, but the compat path should be clearly marked or removed after a release or two.

### B6 — `.env` mismatch with code
Local `.env` has only `BOT_TOKEN` + `CHAT_ID`; code reads `ALLOWED_CHAT_IDS` / `GREETING_CHAT_ID`. `CHAT_ID` is ignored everywhere → silent.
**Fix:** support `CHAT_ID` as alias or error on unknown-but-suspicious keys; at minimum log ignored env keys.

### B7 — `_run_daily_greetings` grace window re-checks in-memory only
Grace-window dedupe uses the process-local `sent_keys` set plus DB `scheduler_jobs`; fine, but `active_sent` cleanup (`>500` branch) keys off `valid_dates` computed from *current* subscriber list — a subscriber added later can't collide anyway. Low risk; noted for completeness.

---

## 3. Optimizations (throughput / RPM / latency / DB)

### O1 — LLM call budgeting: the big RPM lever
Current model: every user message → `PrepareAgentNode` (1 call) + up to `MAX_AGENT_STEPS=5` Think calls; greetings/analysis/monitor each add more; `concurrent_updates=True` means bursts multiply. Nothing caps in-flight LLM calls or enforces RPM.

Recommendations (in priority order):
1. **Global LLM semaphore + RPM budget** in `llm.py`/`run.py` wiring: `asyncio.Semaphore(N)` for interactive turns and a separate budget for background flows (greetings/analysis/monitor). When background budget is exhausted, defer — greetings already have grace windows, analysis can wait, monitor is every 3h.
2. **Native tool calling instead of JSON-in-text.** The custom `{"thought","action","args"}` protocol costs tokens on every turn and forces re-serialization. OpenAI-compatible endpoints (including Kitani) support `tools=` parameter; `output_schema.py` validation could stay as a guard. Big win: fewer repair rounds, fewer empty-response retries (`llm.py` already retries ValueError on empty).
3. **Prompt caching / prefix stability.** The system prompt + tool docs are static per config; with providers that support prompt caching (or at least stable prefixes), keep tool docs byte-identical and don't inject volatile facts into the system slot — put them in a trailing system/user message so the cached prefix stays valid.
4. **Cheaper model for background work.** Silent analysis (`ExtractSignalsNode`) doesn't need the primary model. Add `AI_MODEL_BACKGROUND` (small/cheap model) — cuts RPM cost substantially since analysis runs on every batch of 5 messages.
5. **Token accounting.** `llm.py` ignores `response.usage`; record prompt/completion tokens in `BotStats` (extend `record_llm_call`) → `/status` shows actual spend and you can set a per-day budget alarm.

### O2 — SQLite: connection churn
`memory.py` opens a fresh `sqlite3.connect` per operation (read or write), behind one global `_write_lock` RLock. With `concurrent_updates=True` + scheduler + to_thread calls this is a lot of connect/pragma churn.
- Use a **per-thread connection pool** (thread-local connections, `check_same_thread=False` not needed since each thread gets its own) or a small queue of connections.
- Set `PRAGMA synchronous=NORMAL` (safe under WAL) — big write-speedup.
- `_init_db()` runs migrations on every `ConversationMemory()` construction — fine once, but tests construct repeatedly; cache by path.

### O3 — Idle-analysis fan-out is unbounded
`scheduler_loop` spawns `idle_analysis` **every 30s tick** for every chat with messages, each doing a full LLM call if batch threshold met. With N chats and 30s ticks this is N extra LLM calls per 30s in the worst case (mitigated by the batch gate, but a chat with exactly 5 new messages gets analyzed, then the next tick it's re-evaluated).
- Add a per-chat "last analysis at" cooldown (e.g. don't re-analyze same chat within `ANALYSIS_IDLE_MINUTES` regardless of batch state — currently the batch gate handles this only partially since `mark_messages_analyzed` advances).
- Run analysis with the background LLM budget (O1.1) so bursts of chats don't spike RPM.

### O4 — Monitor does sequential news searches per interest
`collect_fresh_alerts_for_chat` loops interests sequentially, each doing `search_news` + possible `web_search`. With 5 interests that's 5–10 HTTP round trips per chat per 3h cycle.
- Parallelize per-interest fetches with `asyncio.gather` (they're already in `to_thread` territory) or `concurrent.futures`.
- Cache news results per query for the cycle (dedupe identical queries across chats).

### O5 — No HTTP client reuse in tools
`web.py`, `github_tool.py`, `webhooks.py` each create `httpx.Client(...)` per call (except where passed in). Connection reuse (keep-alive) + a shared client would cut latency and TCP/TLS overhead for repeated searches.
- Shared module-level `httpx.Client` with strict timeout, closed on shutdown (mirror `post_shutdown` closing the LLM client).

### O6 — No response caching for stable data
Weather (30–60 min TTL), GK/facts, GitHub release checks, and web search results for identical queries within a few minutes are all cacheable in-memory (TTL dict). This directly reduces external API RPM and LLM re-triggering.

### O7 — `get_history` + full history resend per turn
`PrepareAgentNode` sends last `history_limit=20` messages + facts + traits + tool docs + persona every turn. At 20 messages this is fine, but consider:
- Summarize older history (a rolling summary row in DB) instead of raw resend once chats get long.
- `MAX_HISTORY_MESSAGES` is env-tunable already — good.

### O8 — Docker healthcheck is a DB liveness check only
`Dockerfile` healthcheck only verifies the SQLite file opens — it doesn't prove the bot is polling. A hung polling loop with a healthy DB passes.
- Better: an in-process HTTP health endpoint (aiohttp is already a PTB dep) or check `BotStats.last_scheduler_heartbeat` age via a tiny `run.py --healthcheck` mode.

---

## 4. Improvements (code quality / architecture)

### I1 — `handlers.py` (918 lines) and `memory.py` (1513 lines) are god modules
- Split `handlers.py` into per-domain command modules (`commands_greetings.py`, `commands_memory.py`, `commands_status.py`, ...) registered from a table; `run.py`'s 20+ `add_handler` lines become a loop.
- Split `memory.py` into repository classes (`MessageRepo`, `ReminderRepo`, `InitiativeRepo`, `OutboxRepo`, ...) over a shared connection factory. The migration system is fine; keep it but isolate it.

### I2 — Duplicate agent-protocol prompts
`flows.py::_build_agent_protocol_prompt` (unused legacy?) vs `agent/context_builder.py::build_agent_protocol_prompt` — two prompt builders with overlapping content. Keep one, delete the other. (Verify `flows.py:60` is dead.)

### I3 — `ToolSpec.parameters` as free-text strings
`validate_tool_args` parses `"int (required)"` style strings with regexes (`_is_param_required`, `_expected_type_ok`). Fragile and un-IDE-friendly.
- Replace with typed param metadata: `dataclass ParamSpec(name, type, required, default, description)`. Validation becomes trivial, and you can auto-generate a JSON Schema for native tool calling (see O1.2).

### I4 — Config surface is huge and unvalidated at runtime
`.env.example` has ~60 keys. `BotConfig.from_env` validates some (HH:MM, URLs) but many numeric bounds are silent.
- Add a `juli config check` CLI that prints resolved config (secrets redacted) — huge for debugging deploys.
- Consider pydantic-settings or a single `validate_config()` report instead of scattered `_parse_*` raises.

### I5 — Logging: no structured output, no per-turn correlation
Logs are plain text. With concurrent updates, interleaved turns are hard to trace.
- Add `chat_id` + a short `turn_id` (uuid4 hex[:6]) to every log line in a handler; propagate into `ToolContext`. JSON logging optional behind `LOG_FORMAT=json` (Docker already uses json-file driver).

### I6 — Tests: no coverage gate, no async tests for scheduler paths
74 tests, good breadth, but `scheduler_loop`, greeting grace windows, and outbox retry under real `RetryAfter` are only partially covered. Add:
- `pytest-cov` with a floor (e.g. 70%) in CI.
- Property-style tests for `compute_next_run` (cron/daily/weekly edge cases, DST).
- A fake-clock harness for scheduler (there's already `now_utc` injection in places — extend it).

### I7 — README drift
README documents the old flat structure in places; after the `juli/` rewrite it should be regenerated (architecture diagram, env table auto-generated from `.env.example`, deployment section for both Docker + systemd).

### I8 — `webhooks.json` discovery is silent
If `WEBHOOKS_CONFIG_PATH` points at a missing file, `load_webhooks_config` returns `{}` and the tool says "no actions configured" — indistinguishable from "not set up yet". Log a warning once at startup (config validation already does this — surface it in `/status` too).

---

## 5. Feature ideas

Ranked by (value ÷ effort) for a personal-assistant bot:

### F1 — Voice notes (high value, medium effort)
`allowed_updates=Update.ALL_TYPES` is already on. Add voice handler: download `.oga`, transcribe via Whisper-compatible endpoint (same OpenAI client), feed transcript into `run_agent_flow`. Juli already has the plumbing for text-in.

### F2 — Image understanding (medium value, medium effort)
PTB gives `photo` updates; pass to a vision-capable model in `AI_MODELS` fallback list, or a dedicated `AI_VISION_MODEL`. "What's this?" → answer.

### F3 — Digest / weekly recap (high value, low effort)
You already have: analyzed traits, notes, todos, reminders, initiative log. A `/recap` command + weekly scheduler job that composes "your week" from DB data (no LLM needed for stats, optional LLM for prose). Uses existing outbox for delivery.

### F4 — Multi-user / group support with per-user identity (medium value, low-medium effort)
`chat_id` is already the identity key everywhere. Add `user_id` column to messages, per-user facts/notes scoped by user, and group-chat gating (`/start` in groups). Enables family/friend groups.

### F5 — Inline keyboard actions for reminders/todos (medium value, low effort)
You have `CallbackQueryHandler` + `pending_actions` + `format_confirmation_keyboard`. Extend to: "snooze 10m", "mark done", "reschedule" buttons on todo/reminder messages. The confirmation machinery is 90% there.

### F6 — Calendar integration (medium value, medium effort)
Google Calendar via webhook tool pattern you already have (`trigger_external_action` → n8n). Or a `calendar` tool with ICS URL fetch (read-only) — "what's on today" fits the daily-brief pattern perfectly.

### F7 — Location-aware proactive alerts (medium value, low effort)
Monitor already does news/events per interest. Add geo-aware event search (city from subscriber profile is already used for events). Could use a free events API (e.g. Eventbrite search) keyed by subscriber city.

### F8 — `/explain` mode for tool results (low effort, polish)
When a tool returns raw data (stock quotes, GitHub JSON), offer a one-tap "explain" button that runs a summarization flow. Reuses `run_agent_flow` with `depth=1`.

### F9 — Habit/streak tracking (low-medium value, low effort)
You have `persona_days` (distinct chat days) already. Generalize to user-defined habits with streaks — "remind me to stretch daily" already works via reminders; add streak display in `/status` or daily brief.

### F10 — Self-hosted metrics endpoint (ops value, low effort)
Expose `BotStats.snapshot()` on a tiny HTTP port (`aiohttp` webserver in PTB) for Prometheus/Uptime Kuma. Pairs with O8.

### F11 — Conversation search (medium value, low effort)
`/search <query>` over `messages` table (FTS5 virtual table — SQLite built-in). You have the data; retention pruning is already configurable.

### F12 — Plugin/hook system for custom tools (medium value, medium effort)
Tool registry is clean; add `tools.d/` directory where each `.py` registers via a `register(registry)` entry point. Lets the user add tools without touching core.

---

## 6. Suggested sequencing

| Phase | Items | Why first |
|---|---|---|
| 1. Correctness | B1, B2, B3, B6 + O2 pragmas | Small diffs, remove real bugs |
| 2. RPM headroom | O1.1 (semaphore/budget), O1.4 (background model), O6 (cache), O5 (shared client) | `concurrent_updates=True` makes these the top throughput risk |
| 3. Structure | I1 (split handlers/memory), I3 (typed params), I2 (dedupe prompts) | Prepares for native tool calling (O1.2) and F12 |
| 4. Native tools | O1.2 + I3 | Biggest latency/token win once params are typed |
| 5. Features | F3 (recap), F5 (inline actions), F11 (search), then F1 (voice) | Cheapest user-visible value |
| 6. Ops | O8 + F10 (health endpoint), I5 (structured logs), I6 (coverage gate) | Observability for everything above |

---

## 7. Quick wins (< 1 day each)

1. `parse_bool` helper for the 3 `bool(args.get(...))` sites — 30 min.
2. Replace `hash(first_title)` with `compute_alert_hash` — 15 min.
3. `PRAGMA synchronous=NORMAL` in `_raw_connect` — 5 min.
4. Log ignored env keys (`CHAT_ID`) at startup — 20 min.
5. TTL cache for weather + GK (you already have `daily_briefs` caching pattern to copy) — 2 h.
6. `/status`: add LLM token totals + scheduler heartbeat age — 2 h.
7. Remove dead `ensure_production_config` or wire it — 5 min.