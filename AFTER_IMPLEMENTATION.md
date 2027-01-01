# Juli — What Changes After Implementing All of `ANALYSIS.md`

_Read-later doc · written 2026-12-30 · baseline commit `22961ca` · nothing implemented yet._
_Line references are against the baseline; anything marked "estimate" is a rough guess, not measured._

This is the "after" picture: what you'd notice as a user, what changes operationally, what gets faster/cheaper, and what to watch during the rollout. It maps directly to the IDs in `ANALYSIS.md` (B = bugs, O = optimizations, I = improvements, F = features).

---

## 1. One-paragraph summary

Juli keeps the same architecture (PocketFlow agent loop, SQLite WAL store, PTB polling, outbox + scheduler leases) but becomes **predictable under load** (no more LLM RPM spikes from concurrent updates or background jobs), **correct on the small things** (boolean args, alert idempotency, env detection), **cheaper per message** (background model, prompt-cache-stable prefix, HTTP response caching, native tool calling), and **easier to extend** (split modules, typed tool params, plugin directory). On top of that you gain roughly a dozen user-facing features — voice notes, weekly recap, inline reminder buttons, chat search, an `/explain` button, a health endpoint — without changing how you talk to the bot.

---

## 2. What you actually notice as a user

### 2.1 Bugs that stop happening (B1, B2, B6)

| Today | After |
|---|---|
| Saying "show my to-dos including done" can silently return the wrong list when the model emits `"false"` as a string (`bool("false")` is `True`). | Booleans are parsed properly in all three tools — muted interests stay muted, done todos stay hidden. |
| An alert that was already sent can be sent **again** after a bot restart within the same hour (idempotency key used Python's randomized `hash()`). | Alerts are deduped with the deterministic sha256 hash already in `monitor.py`; a restart never re-delivers an already-sent alert. |
| `CHAT_ID` in your `.env` is silently ignored; you have to know the real key is `ALLOWED_CHAT_IDS` / `GREETING_CHAT_ID`. | `CHAT_ID` is accepted as an alias (B6); unknown/ignored env keys are logged at startup so a typo never goes unnoticed. |

### 2.2 Behaviour you'll see improve

- **Faster answers when you send several messages quickly.** Right now `concurrent_updates=True` (since `22961ca`) lets multiple turns run in parallel, each doing up to 1 + `MAX_AGENT_STEPS` LLM calls with no cap. After O1.1, interactive turns share a global concurrency budget (e.g. 2 in flight), so parallel messages queue instead of hammering the API — fewer 429s, shorter waits, no wasted retries.
- **Background work never steals your turn.** Greetings, silent analysis, and the 3h monitor use a *separate*, smaller budget (O1.1). If you're chatting, the scheduler waits rather than competing.
- **Cheaper background analysis.** Silent analysis runs on a small/cheap model (`AI_MODEL_BACKGROUND`, O1.4) instead of the primary one — its output is only validated JSON facts, not conversation.
- **Fewer tool-misuse loops.** With native tool calling (O1.2) the model no longer writes `{"thought","action","args"}` by hand, so the "invalid JSON → repair → retry" cycle mostly disappears; tool args come back typed and validated by the same code path.
- **Repeated questions are instant.** Weather (30–60 min TTL, O6), GK facts, and identical web searches within a short window return cached results — no external API call, no LLM re-trigger.
- **`/status` becomes genuinely useful.** After O1.5, I5 and F10 it shows: prompt/completion token totals, spend estimate, scheduler heartbeat age, and a real health endpoint you can point Uptime Kuma / Prometheus at (O8, F10). Today the Docker healthcheck only proves the SQLite file opens.

### 2.3 New things you can do (features F1–F12)

| Feature | What you'd do | What it reuses |
|---|---|---|
| Voice notes (F1) | Send a voice message; Juli transcribes (Whisper-compatible endpoint) and replies. `Update.ALL_TYPES` is already enabled. | Same `run_agent_flow` text path |
| Images (F2) | Send a photo + question; answered by a vision-capable model in your model list. | Model fallback chain in `llm.py` |
| Weekly recap (F3) | `/recap` — "your week": todos done, notes added, reminders fired, inferred interests, initiative stats. Plain DB data, LLM prose optional. | Analyzed traits, notes, todos, initiative_log, outbox delivery |
| Group chats (F4) | Add Juli to a group; per-user facts/notes scoped by user id. | `chat_id` identity key everywhere |
| Inline buttons (F5) | Reminders/todos carry "Snooze 10m", "Mark done", "Reschedule" buttons. | Existing `CallbackQueryHandler` + `pending_actions` + confirmation keyboard |
| Calendar (F6) | Read-only Google Calendar / ICS URL tool — "what's on today". | Webhook tool pattern (`trigger_external_action`) + daily-brief slot |
| Location-aware events (F7) | Event alerts matched to subscribed city. | Monitor's existing city query |
| `/explain` (F8) | One-tap button on raw tool output (stock quotes, GitHub JSON) → plain-language summary. | `run_agent_flow` at `depth=1` |
| Habit streaks (F9) | Daily habit reminders with a streak count in `/status` or brief. | Reminders + `persona_days` table pattern |
| Health endpoint (F10) | `:PORT/health` for uptime monitoring. | PTB's bundled aiohttp |
| `/search` (F11) | Search your own past chats (SQLite FTS5 virtual table). | `messages` table already stores everything |
| Plugin dir (F12) | Drop a `.py` in `tools.d/` with `register(registry)` — no core edits. | Clean `ToolRegistry.register()` API |

---

## 3. Performance, cost, and reliability — expected effects

All numbers below are **estimates** based on code shape (calls per turn, 30s scheduler tick, 3h monitor cycle); verify with real `BotStats` after O1.5 lands.

### 3.1 LLM calls per user message

| Path | Today (worst case) | After |
|---|---|---|
| Direct answer | 1 (`PrepareAgentNode` think) | 1 |
| 2 tool calls | 1 + 2 think + 2 tool exec = 3 LLM calls | 3 LLM calls, but ~30–40% fewer prompt tokens (no hand-written JSON scaffolding, stable cached prefix) |
| Invalid JSON | +1 repair round each failure | Repair mostly eliminated with native tool calling |
| Empty/429 | Retry + model fallback | Same, plus a concurrency gate so bursts don't trigger it in the first place |

### 3.2 Background load

- **Idle analysis (O3):** today the scheduler spawns `idle_analysis` every 30s tick for every chat with messages; the batch gate limits it, but a chat sitting at the threshold gets re-evaluated each tick. After adding a per-chat cooldown it runs at most once per `ANALYSIS_IDLE_MINUTES` per chat. With 5 chats that's roughly **1 call per 10 min instead of up to 5 per 30s** — the single biggest RPM reduction.
- **Monitor (O4):** sequential per-interest news fetches → parallel (`asyncio.gather`), plus per-cycle query cache. A chat with 5 interests goes from 5–10 serial HTTP round trips to 1 parallel batch. Cycles where no interest changed cost almost nothing.
- **Cache hits (O6):** typical repeated queries (weather for "today", same GK prompt) return from memory — 0 external calls. Estimate: 20–40% of tool calls hit cache in a personal single-user bot.

### 3.3 Latency

- Shared `httpx.Client` (O5): keep-alive removes a TCP+TLS handshake per search/fetch (~50–150 ms saved each).
- Prompt caching (O1.3): providers that cache stable prefixes cut time-to-first-token and prompt token cost; the system prompt + tool docs stay byte-identical because volatile facts move to a trailing message.
- Account: keep the tool docs ordering deterministic — that's what makes the cache hit.

### 3.4 Database

- `PRAGMA synchronous=NORMAL` under WAL (O2): writes stop waiting for an fsync per commit — typically a **2–5× speedup** on the small per-message inserts, with the usual WAL caveat (a power loss can lose the last few transactions, never corrupt the DB).
- Per-thread connection pool (O2): no more `sqlite3.connect` + 3 PRAGMAs on every read/write; with concurrent updates + scheduler threads this removes the main hot-path overhead.
- Migration-on-construct cached by path (O2): tests get faster; production barely notices.

### 3.5 Reliability

- B2 fix removes the one real duplicate-delivery window that exists today (restart within the same hour).
- O4's `with_timeout` + bounded thread pool (B4) stops orphan threads from piling up if a tool hangs; today `run_with_timeout` can leave a stuck thread behind per timeout.
- O8 + F10 give you a health signal that actually reflects "is Juli polling and did the scheduler tick recently", not just "does the DB file open".

---

## 4. What changes for you as the operator

- **New env keys** (all optional, defaults preserved): `AI_MODEL_BACKGROUND`, `AI_VISION_MODEL`, `LOG_FORMAT=json`, `LLM_MAX_CONCURRENCY`, `LLM_BACKGROUND_MAX_CONCURRENCY`, `SEARCH_CACHE_TTL_MINUTES`, `WEATHER_CACHE_TTL_MINUTES`, `HEALTH_PORT`.
- **New CLI surface** (I4): `python -m juli config check` prints the resolved config with secrets redacted; `python -m juli healthcheck` does the polling-aware check the Dockerfile can call.
- **New tests + CI gate** (I6): `pytest-cov` with a coverage floor; scheduler tests get a fake-clock harness. Expect CI to be slower (~1 min more) and stricter — a coverage drop fails the build.
- **Less log noise, more signal** (I5): every log line from a turn carries `chat_id` + a 6-char `turn_id`; concurrent turns become traceable. Optional JSON format for Docker aggregation.
- **Docker/systemd**: "new" healthcheck command; no container layout change (same volumes, same `run.py` entry).
- **`/status`** grows: token totals, spend estimate, heartbeat age, active background jobs count.

---

## 5. Risks and trade-offs to know before the rollout

| Item | Risk | Mitigation |
|---|---|---|
| Native tool calling (O1.2) | Your Kitani endpoint may not support `tools=` or may behave differently for some models in the fallback list | Keep `output_schema.py` validation as a guard; keep the JSON protocol as a per-model fallback flag |
| `synchronous=NORMAL` (O2) | Losing the last few messages on a power cut | Backups already exist; `synchronous=FULL` stays available via env if you want it |
| Concurrency budget (O1.1) | A too-small budget makes busy moments feel sequential | Tunable env knobs; start at 2 interactive / 1 background |
| Background model (O1.4) | A weaker model degrades trait extraction quality | Validate output; fall back to primary when the background model returns invalid JSON |
| Splitting `memory.py` (I1) | Big refactor diff, migration risk | Do it behind the existing public method names; schema and migrations untouched |
| Changing the prompt prefix (O1.3) | First turn after deploy loses the cached prefix | One-time cost; cache warms immediately after |
| Plugin loading (F12) | Bad `tools.d/*.py` crashes startup | Load lazily with try/except + log; skip broken plugins |
| FTS5 `/search` (F11) | SQLite build may lack FTS5 (rare on the python:3.12-slim image — it has it) | Feature-detect at startup, disable command if missing |
| Voice notes (F1) | Whisper endpoint not on your Kitani plan / download size | Config-toggleable; falls back to "please type it" reply |

---

## 6. Definition of done — checks after implementing everything

1. `ruff check juli run.py tests scripts` clean; `pytest` green with coverage ≥ floor.
2. Startup log shows: config check passes, schema v3, WAL, allowlist mode, background model, concurrency budgets.
3. `/status` shows token totals and a fresh scheduler heartbeat; `/health` returns 200 from outside the container.
4. Send 3 messages in quick succession → no 429 log lines, replies arrive in order of completion, each has a distinct `turn_id`.
5. Trigger an alert, restart the bot within the hour, wait one monitor cycle → alert is **not** re-sent (B2 regression test).
6. `"include_done": "false"` (string) returns open todos only (B1 regression test).
7. Weather query twice in 10 minutes → second returns from cache (debug log line, no HTTP request).
8. `tools.d/sample.py` registers a `ping` tool; `/help` lists nothing new but the model can call `ping` (F12).
9. Voice note → transcript → reply within `TURN_TIMEOUT_SECONDS` (F1).
10. `CHAT_ID` set in `.env` → recognized as allowlist/greeting chat (B6).

---

## 7. What does **not** change

- The way you chat with Juli: same commands, same JSON-in / Telegram-out choreography, same confirmation buttons.
- SQLite schema version stays 3 — no data migration, no DB rewrite. All new tables/columns are additive if any.
- Deployment shape: same `run.py` entrypoint, same volumes, same scheduler/outbox/lease mechanism.
- The bot's persona and prompt behaviour: persona text untouched, response style rules untouched.
- Existing tests keep passing — no public tool names or commands are removed; the JSON protocol remains a fallback even after native tool calling lands.

---

## 8. Timeline / effort sketch (single developer, estimates)

| Phase | Contents | Rough effort |
|---|---|---|
| 1 | B1, B2, B3, B6, `synchronous=NORMAL` | ~half day |
| 2 | LLM budget + background model + caches + shared client | ~1–2 days |
| 3 | Split handlers/memory, typed params, dedupe prompts | ~2–3 days (the risky one) |
| 4 | Native tool calling | ~1 day + endpoint testing |
| 5 | Features F3, F5, F11, then F1 | ~1 day each; F1 needs a Whisper endpoint |
| 6 | Health endpoint, structured logs, coverage gate | ~half–1 day |

Total: roughly **8–11 focused days** for everything in `ANALYSIS.md`; phases 1–2 alone deliver most of the RPM and correctness value in ~2 days.
