# Juli (`pocketflow_bot`)

**Juli** is a smart, friendly, time-aware multi-tool AI assistant on Telegram built with [PocketFlow](https://github.com/The-Pocket/PocketFlow), powered by the OpenAI-compatible [OpenRouter API](https://openrouter.ai/api/v1), with hardened SQLite persistence, zero-extra-key tools, webhook automations, and proactive background monitoring.

## Architecture

```mermaid
flowchart LR
    TG["Telegram User"] --> H["juli/handlers.py"]
    H --> P["PrepareAgentNode"]
    P --> T["ThinkNode (LLM + JSON Repair + 429 Fallback)"]
    T -- "call_tool (<= 5 steps)" --> E["ExecuteToolNode (ToolRegistry)"]
    E -- "untrusted_output fenced" --> T
    E -- "requires_confirmation" --> C["SQLite pending_actions + Inline Buttons"]
    T -- "repair" --> T
    T -- "finish" --> S["SaveAgentReplyNode (SQLite WAL)"]
    C --> S
    S --> TG

    subgraph BG["Background Scheduler (juli/scheduler.py)"]
        G["IST Greetings + Weather"]
        R["Reminders & Cron AI Tasks"]
        A["Silent Interest Analysis"]
        M["Proactive Watcher + Quiet Hours"]
        B["Daily SQLite Online Backup"]
    end
```

## Key Capabilities

- **Friendly & Time-Aware**: Warm emoji-friendly assistant using `IST` by default (per-chat override via `/settz`), checking in on **breakfast**, **lunch**, **dinner**, and **sleep**, and sending scheduled greetings with live weather.
- **Resilient PocketFlow Agent Loop**: Hybrid ReAct JSON loop with up to **5 tool steps**, live Telegram status updates, lenient JSON repair retries, and `AI_MODELS` fallback on HTTP `429` rate limits.
- **Beautiful, Non-Repetitive Formatting (`juli/formatter.py`)**: Safe Markdown→Telegram HTML plugin (bold headings, blockquotes, links, inline/fenced code, bullets, auto plain-text fallback) with rotating visual layouts so consecutive messages never look repeated.
- **Morning Special Days & Exam GK**: Morning greetings include today's observances, festivals, historical events, inventions, inaugurations, and India highlights from Wikimedia On This Day + Google News RSS (also on demand via `/today`).
- **Nightly Software & Product Releases**: Night greetings include today's major software/product releases strictly point-wise, **max 5**, aggregated from GitHub Releases, Hacker News Algolia, and tech news (also via `/releases`).
- **GitHub Tool Plugin (`juli/tools/github_tool.py`)**: Search public repositories, inspect repo stats, and fetch latest releases (optional `GITHUB_TOKEN` for higher rate limits).
- **Zero-Extra-Key Tool Suite (`juli/tools/`)**:
  - **Web search & reader**: DuckDuckGo (`ddgs`) + SSRF-safe HTML/plain-text reader (blocks private/loopback/metadata IPv4 & IPv6 literals, capped at 6,000 chars)
  - **Weather & time**: Open-Meteo current weather, 3-day forecast (high/low, rain probability), UV index, US AQI/PM2.5, and local time lookup
  - **News & stocks**: Google News RSS + `yfinance` for Indian (`.NS` / `.BO`) and global tickers
  - **Personal memory**: SQLite notes, to-dos, and long-term **facts** (survive `/clear`, viewable via `/memory`)
  - **Reminders & cron scheduler**: One-time, `daily`, `weekdays`, `weekly`, and full **5-field cron expressions** — both plain reminders and scheduled AI/tool tasks
  - **External apps via webhooks**: Named n8n / Make / Zapier actions configured in gitignored `webhooks.json` (template: `webhooks.example.json`) with `${ENV_VAR}` placeholders
- **Silent Interest & Personality Monitoring**:
  - Background batch analyzer (every 5 messages or 10-min idle gap) captures interests, topics, places, events, and subtle personality traits
  - Proactive watcher checks every **3 hours** (configurable), deduplicates via `seen_alerts`, caps at **3 fresh items/cycle**, and supports optional **Quiet Hours** queuing (`QUIET_HOURS_ENABLED=true`)
  - Full privacy controls via `/privacy on|off|reset` and data portability via `/export`
- **Hardening, Safety & Observability**:
  - SQLite **WAL mode**, `busy_timeout=5000`, `foreign_keys=ON`, write lock serialization, `PRAGMA user_version` migrations, WAL checkpoint on shutdown, and rolling online backups (`sqlite3.Connection.backup`)
  - Strict connect/read HTTP timeouts across all external tools (`juli/tools/security.py`)
  - Indirect prompt-injection fencing (`<untrusted_external_content>`) with breakout-tag escaping
  - Inline Telegram confirmation buttons (`✅ Confirm` / `❌ Cancel`, 10-min expiry, replay-protected) before deletes and external webhook actions
  - Startup validation of `AI_BASE_URL`, `HH:MM` schedules, and `webhooks.json`
  - `/status` health command reporting uptime, models, LLM fallbacks/failures, DB size/mode/schema version, next job, last monitor run, and last backup
  - `httpx` / `httpcore` loggers raised to `WARNING` so bot tokens are never written to logs

## Project Structure

```text
run.py                    # Entry point & command/callback wiring
Dockerfile                # Multi-stage non-root image with SQLite healthcheck
docker-compose.yml        # 24/7 deployment with persistent ./data volume
deploy/juli.service       # Optional systemd service unit template
scripts/backup_db.py      # Standalone CLI SQLite online backup script
pyproject.toml            # Ruff & pytest configuration
.github/workflows/ci.yml  # CI running ruff check & pytest
webhooks.example.json     # Template for n8n/Make/Zapier webhook actions
juli/
  config.py               # Environment config, validation & BotConfig
  stats.py                # Thread-safe runtime metrics for /status
  time_utils.py           # IST formatting, quiet hours, care prompts & cron math
  memory.py               # WAL SQLite store, migrations, backups, export & privacy
  llm.py                  # OpenRouter client with AI_MODELS fallback & stats
  flows.py                # PocketFlow agent loop, greeting & analyzer flows
  monitor.py              # Silent interest analysis & deduplicated alerts
  handlers.py             # Telegram commands, confirmations, /status, /export, /privacy
  scheduler.py            # Greetings, reminders/cron, analysis, alerts, quiet hours & backups
  tools/
    security.py           # Strict HTTP timeouts & prompt-injection fencing
    registry.py           # ToolSpec, ToolContext, ToolRegistry
    web.py                # DuckDuckGo search & SSRF-safe webpage reader
    weather.py            # Open-Meteo current + forecast + UV + AQI & time
    news_stocks.py        # Google News RSS & yfinance stock quotes
    personal.py           # Notes, to-dos & long-term facts
    reminders.py          # One-time, recurring & cron reminders/AI tasks
    interests.py          # Conversational control over tracked interests
    webhooks.py           # Named n8n/Make/Zapier external app triggers
tests/
  test_time_utils.py      # IST, cron rollover & quiet hours tests
  test_memory.py          # WAL, migrations, backup, export & replay tests
  test_tools.py           # SSRF, injection escaping, weather, news, stocks & webhooks
  test_flows.py           # Agent loop, JSON repair, fallback stats & fencing
  test_monitor.py         # Silent analysis, privacy pause & alert dedup
  test_handlers.py        # Message split, /status & confirmation expiry/replay
```

## Quick Start (Local)

```bash
git clone https://github.com/sthivar9/pocketflow_bot.git
cd pocketflow_bot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: configure external apps (Twitter/X, WhatsApp, email via n8n/Make/Zapier)
cp webhooks.example.json webhooks.json
python run.py
```

## Deployment

### Docker Compose (Recommended for 24/7 Hosting)

```bash
cp .env.example .env
# Fill in BOT_TOKEN and AI_API_KEY in .env
docker compose up -d --build
docker compose logs -f
```

SQLite data and rolling backups persist under `./data`. Uncomment the `webhooks.json` volume mount in `docker-compose.yml` if you configure external app webhooks.

### systemd

Copy `deploy/juli.service` to `/etc/systemd/system/juli.service`, adjust paths/user, then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now juli
sudo journalctl -u juli -f
```

### Manual Backup

```bash
python scripts/backup_db.py --keep 7
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `BOT_TOKEN` | *(required)* | Telegram bot token from `@BotFather` |
| `AI_API_KEY` | *(required)* | OpenRouter (or OpenAI-compatible) API key |
| `AI_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible API endpoint |
| `AI_MODEL` | `openrouter/free` | Primary model identifier |
| `AI_MODELS` | `openrouter/free` | Comma-separated fallback model list on `429`/errors |
| `ALLOWED_CHAT_IDS` | *(blank = open)* | Comma-separated chat IDs allowed for personal tools, `/status`, `/export`, webhooks & monitoring |
| `WEATHER_CITY` | `New Delhi` | Default city for weather & greetings |
| `USER_TIMEZONE` | `Asia/Kolkata` | Default IANA timezone (displayed as `IST`) |
| `GREETING_CHAT_ID` | *(blank)* | Optional chat ID auto-subscribed on startup |
| `MORNING_TIME` / `AFTERNOON_TIME` / `EVENING_TIME` / `NIGHT_TIME` | `08:00` / `13:00` / `18:00` / `22:00` | Daily greeting times (`HH:MM`) |
| `MORNING_GK_ENABLED` | `true` | Include today's special day, festivals, history & exam GK in morning greetings |
| `NIGHT_RELEASES_ENABLED` | `true` | Include max-5 major software & product releases in night greetings |
| `GITHUB_TOKEN` | *(blank)* | Optional GitHub token for higher public API rate limits |
| `MAX_AGENT_STEPS` | `5` | Max tool calls per message |
| `ANALYSIS_BATCH_SIZE` | `5` | New messages before silent interest analysis runs |
| `ANALYSIS_IDLE_MINUTES` | `10` | Idle gap before silent analysis runs |
| `MONITOR_INTERVAL_HOURS` | `3` | Proactive news/events check cadence |
| `MONITOR_MAX_ALERTS_PER_CYCLE` | `3` | Max fresh alerts per cycle |
| `QUIET_HOURS_ENABLED` | `false` | Queue proactive alerts overnight when `true` |
| `QUIET_HOURS_START` / `QUIET_HOURS_END` | `23:00` / `07:00` | Quiet hours window (`HH:MM`) |
| `BACKUP_INTERVAL_HOURS` | `24` | Automated SQLite online backup interval |
| `BACKUP_KEEP_COUNT` | `7` | Rolling backup snapshots retained |
| `WEBHOOKS_CONFIG_PATH` | `webhooks.json` | Path to named webhook definitions |
| `ALLOW_LOCAL_WEBHOOKS` | `false` | Permit private/local webhook targets (for self-hosted n8n) |
| `PENDING_ACTION_TTL_SECONDS` | `600` | Confirmation button expiry window |
| `MAX_HISTORY_MESSAGES` | `20` | Recent messages passed as LLM context |
| `DB_PATH` | `data/conversations.db` | SQLite database file path |

## Telegram Commands

- `/start` — Meet Juli & enable daily weather greetings
- `/greet` — Trigger a time-aware greeting with weather (+ morning GK / night releases)
- `/today` — Today's special days, festivals, inventions, inaugurations & exam GK
- `/releases` — Today's major software & product releases (max 5)
- `/weather [city]` — Current weather, 3-day forecast, UV & air quality
- `/setcity <city>` — Change your default city
- `/settz <timezone>` — Override your timezone (e.g., `/settz IST`, `/settz Europe/London`)
- `/greetings on|off` — Enable or pause daily greetings
- `/memory [delete <id>]` — View or remove saved long-term facts
- `/notes` — List saved notes
- `/todos` — List active to-dos
- `/reminders` — List reminders & scheduled cron tasks
- `/hooks` — List configured external app webhook actions
- `/privacy on|off|reset` — Pause, resume, or wipe silently inferred interests/traits/alerts
- `/export` — Download your saved data & settings as JSON
- `/status` — System health, models, DB size/mode/schema, scheduler & backup info
- `/clear` — Clear chat history (saved long-term facts remain)
- `/help` — Show available commands

## Troubleshooting

- **`InvalidToken (404 Not Found)`**: Verify `BOT_TOKEN` in `.env` is the raw token from `@BotFather` with no extra quotes or spaces.
- **`409 Conflict: terminated by other getUpdates request`**: Only one bot instance can poll per token — stop any duplicate `run.py` process or container.
- **Frequent `429 RateLimitError` on free models**: Set `AI_MODELS=openrouter/free,google/gemma-4-26b-a4b-it:free` so Juli automatically falls back.
- **Webhook rejected as non-public IP**: If running n8n locally on your LAN/Docker network, set `ALLOW_LOCAL_WEBHOOKS=true` in `.env`.

## Development & Tests

```bash
pip install ruff pytest
ruff check juli run.py tests scripts
pytest
```

## License

Licensed under the [MIT License](LICENSE).