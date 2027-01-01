# Juli — What Changes If Everything in `ANALYSIS.md` Ships

_Companion doc to `ANALYSIS.md` · written 2026-12-30 · read later: this is the "after" picture._

Nothing here is implemented yet. This is the expected end state if all sections (B, O, I, F) are done, in the suggested order.

---

## 1. The one-paragraph version

Juli stops being "a bot that answers messages and sometimes gets rate-limited" and becomes a steady, budgeted assistant: **fewer LLM calls per conversation** (native tool calling, cached prefixes, cheap model for background work, hard concurrency budget), **no duplicate/ghost messages** (proper sha256 idempotency keys, no always-true boolean bugs), **faster and quieter under load** (shared HTTP clients, connection pooling, response caches, no 30-second fan-out storms), and **more things it can do** (voice notes, weekly recap, inline snooze/done buttons, `/search` over chat history, an optional health endpoint). Existing behavior, DB, and `.env` stay valid — it's additive, not a rewrite.

---

## 2. What you will notice as the user

### Chatting
- Replies arrive faster and cost fewer tokens, because the model calls tools natively instead of writing `{"thought","action","args"}` JSON and having it parsed back. Tool failures that used to trigger "repair" round-trips mostly disappear.
- "Remind me to call mom daily at 8" behaves the same, but `snooze 10m`, `mark done`, `reschedule` buttons now appear under reminders/todos (F5).
- `/search sunrise` returns matching past messages/todos/notes from your own history (F11).
- Voice notes work: send a voice message, get a normal text reply (F1). Images too, if a vision model is configured (F2).
- `/recap` gives a weekly digest: what Juli noticed, open todos, coming reminders, initiative stats (F3).
- A one-tap "explain" button appears on dense tool output like stock quotes or GitHub JSON (F8).

### Proactive behavior
- Greetings, morning GK, night releases, alerts, initiatives: same features, but the monitor fetches interests **in parallel** and **caches** results for the cycle, so a 5-interest chat no longer makes 5–10 serial HTTP calls every 3h (O4).
- Orphaned/hung tool threads from timeouts stop piling up (B4), so "Juli is slow for a few minutes" after a burst of timeouts goes away.
- Alert redelivery after a crash/restart within the same hour is gone (B2 — sha256 key instead of randomized `hash()`).

### Commands / status
- `/status` shows **real token usage** (prompt + completion) per day/model, plus scheduler heartbeat age (O1.5, O8). You can see spend without guessing.
- Weather, GK, and repeated web searches return in ~0ms on cache hits (O6).
- `juli config check` prints resolved config with secrets redacted — you can confirm what the bot actually read before restarting (I4).
- `ALLOWED_CHAT_IDS` / `GREETING_CHAT_ID` are respected; a legacy `CHAT_ID` key is accepted as an alias or logged as ignored (B6).

---

## 3. What you will see in logs & metrics

- Every turn log line carries `chat_id` and a short `turn_id` (e.g. `turn=9f3a2b`), so concurrent updates are traceable (I5).
- Optional `LOG_FORMAT=json` for Docker/log aggregators.
- `BotStats` gains: LLM tokens (prompt/completion per model), deferred-background count, cache hit counts, and per-chat last-analysis timestamp.
- A small HTTP endpoint (or `run.py --healthcheck`) reports `BotStats.snapshot()` so Uptime Kuma/Prometheus can alert on "scheduler heartbeat stale" instead of just "DB file exists" (F10 + O8).
- `webhooks.json` missing path surfaces as a startup warning and in `/status` (I8).

---

## 4. What happens to RPM / LLM throughput (the main reason for this work)

| Situation | Before | After |
|---|---|---|
| One user message, 1 tool call | 2–3 LLM calls, custom JSON protocol, ~full prompt tokens | 2 calls, native tools, cacheable prefix |
| Silent analysis after 5 messages | primary model, triggered by 30s scheduler tick per chat | cheap background model, per-chat cooldown, background budget |
| 3 concurrent messages (`concurrent_updates=True`) | all 3 hit the provider simultaneously; 429 → retry/fallback | global semaphore caps in-flight calls; background work yields first |
| Provider 429 | per-model 1.5s/3s backoff, then fallback | same fallback, but fewer requests to begin with |
| Monitor cycle, 5 interests | up to 10 serial HTTP calls + LLM analyses | parallel + cycle cache, same alerts, far fewer requests |
| Repeated "weather in Pune" | fresh HTTP each time | 30–60 min TTL cache |

Net effect: **RPM drops** and burstiness flattens, so the provider's rate limit stops being the bottleneck. Exact numbers depend on your `AI_MODELS`, `MAX_AGENT_STEPS`, and chat volume — measure via the new token counters before/after.

---

## 5. What happens to the database

- Same schema v3; all new data lands in additive migrations (v4+), existing DB upgrades automatically.
- `PRAGMA synchronous=NORMAL` under WAL: commits faster; still crash-safe to WAL semantics. Backup files stay standard SQLite.
- Per-thread connections + connection reuse end the per-call connect/pragma churn; fewer "database is locked" moments under concurrency.
- New tables expected: `messages_fts` (FTS5 index for `/search`), `metrics_daily` or similar for token totals, `habits` if F9 ships, `user_id` column on `messages` for groups (F4).
- `seen_alerts`, `pending_actions`, `initiative_log` get pruned by retention (currently `prune_old_records` only covers outbox/jobs/messages — extend it).
- Backups, retention, WAL checkpoint keep working unchanged.

---

## 6. What happens to the codebase

- `handlers.py` becomes a package of small command modules; `run.py` registers them from a table instead of 20 `add_handler` lines.
- `memory.py` becomes repository classes over a shared connection factory; migrations stay in one place.
- `ToolSpec.parameters` stops being regex-parsed strings — typed `ParamSpec`, which both feeds validation and auto-generates a JSON Schema for native tool calling.
- One protocol prompt builder instead of two (`flows.py` vs `agent/context_builder.py` deduped).
- Dead `ensure_production_config` removed or wired into `run.py`.
- Shared `httpx.Client` owned by `run.py`, closed in `post_shutdown` alongside the LLM client.
- `webhooks.json` validation logged once at startup.

Still a single process, single SQLite file, same deploy (Docker/systemd). No new services required — caches are in-memory, the plugin dir (F12) is optional.

---

## 7. Testing & CI

- `pytest-cov` with a floor (e.g. 70%) in `.github/workflows/ci.yml`; `ruff` already passes.
- New deterministic tests for: cron/`compute_next_run` edges, scheduler grace windows with fake clock, outbox retry with `RetryAfter`, `parse_bool`, alert idempotency key round-trip.
- Async scheduler paths get first-class tests instead of relying on `now_utc` injection where available.
- CI stays `pip install -r requirements.txt && pip install ruff pytest pytest-cov` on Python 3.12, Ubuntu — fast, no external network needed if caches are mocked.

---

## 8. Risks & caveats (read before, not after)

1. **Native tool calling depends on provider support.** Kitani's `/v1/chat/completions` may not fully support `tools=`. Fallback: keep the JSON protocol behind `TOOL_PROTOCOL=json|native`, switch per `AI_MODELS`. Don't delete the parser until native is proven in prod.
2. **Background model swap changes analysis quality.** If `AI_MODEL_BACKGROUND` is too cheap, the traits/interests analysis gets shallower. Keep the analyzer on the primary model until you compare outputs on one week of data.
3. **Global semaphore can queue urgent messages behind background jobs** if the background budget shares the same limiter. Use two limiters: interactive (reserved capacity) vs background (can be starved).
4. **SQLite connection pooling with threads is subtle.** Use thread-local connections (one per worker thread) or a small queue; never share one connection across threads without `check_same_thread=False` + a lock. Wrong pooling can cause subtle `sqlite3.ProgrammingError`.
5. **`synchronous=NORMAL` is safe in WAL but changes durability semantics on power loss** (last few commits can roll back). Acceptable for a personal bot; use `FULL` if you keep financial data in notes.
6. **FTS5 must be compiled into your SQLite build.** Python 3.12 on Windows usually has it; verify with `sqlite3.Connection` before relying on `/search`.
7. **Group support (F4) changes the identity model.** `chat_id` alone stops being "the user"; per-user facts need `user_id` and migration of existing rows to the owner's Telegram ID. Plan this before writing code if group use is a must.
8. **Voice notes add transcription cost.** Whisper-compatible endpoints are usually per-minute billed; add a cap (e.g. 60s per note) and a `/privacy` note.
9. **The health endpoint opens a port.** Bind to localhost only in Docker/systemd; don't expose publicly.
10. **Two prompt builders deduped:** check `flows.py:_build_agent_protocol_prompt` isn't referenced by a test or legacy greeting path before deleting (grep first).

---

## 9. What does NOT change

- Telegram polling mode, bot token, command names (`/start`, `/help`, `/today`, `/releases`, `/weather`, `/setcity`, `/settz`, `/greetings`, `/persona`, `/nudge`, `/memory`, `/notes`, `/todos`, `/reminders`, `/hooks`, `/privacy`, `/export`, `/status`, `/clear`).
- SQLite WAL + backups + outbox + scheduler leases: same reliability design.
- Existing `.env` values work; nothing is required to be set to keep current behavior.
- Persona system, daily briefs, GitHub tools, interest tracking, initiative caps: same rules, faster plumbing.
- Docker/systemd deploy: same commands.

---

## 10. Expected before/after scorecard

| Dimension | Before | After |
|---|---|---|
| Known bugs (B1–B7) | 7 latent | 0 (or documented) |
| LLM calls per interactive turn | 2–3 | 2 (native tools) |
| Background LLM model | primary | cheap model |
| Burst protection | none | global semaphore + budget |
| HTTP round trips in monitor | serial | parallel + cached |
| SQLite connects per op | 1 fresh | pooled |
| Log correlation | none | chat_id + turn_id |
| Feature count | current set | + voice, recap, search, buttons, vision (opt), groups (opt), habits (opt), plugin dir |
| Observability | DB-size healthcheck | health endpoint + token metrics |
| Test gate | none | coverage floor + scheduler/async tests |
| User-visible regressions expected | — | only the caveats in §8 |

---

## 11. Decision points for you

1. **Native tools vs keep JSON protocol** — depends on your provider; test on a branch first.
2. **Group support in scope or later** — affects schema (user_id) and identity everywhere.
3. **F12 plugin dir** — worth it only if you actually plan to add custom tools monthly.
4. **Token budget alarm** — what daily spend threshold should `/status` warn at? (Set once counters exist.)
5. **Which model for background analysis** — pick after A/B on one week of real data.

---

## 12. If you only do half

Even the Phase 1–2 slice alone (B1, B2, B3, B6, O2 pragmas, O1.1 budget, O1.4 background model, O5 shared client, O6 cache) gives you most of the RPM relief and removes every real bug, with no user-facing changes. The later phases are polish and features. Ship Phase 1–2 first, live with it a week, measure with the new counters, then decide on the rest.
