# Juli (`pocketflow_bot`)

**Juli** is a smart, friendly, time-aware multi-tool AI assistant on Telegram built with [PocketFlow](https://github.com/The-Pocket/PocketFlow), powered by the OpenAI-compatible [OpenRouter API](https://openrouter.ai/api/v1), with persistent SQLite memory, zero-extra-key tools, webhook automations, and silent background interest monitoring.

## Key Capabilities

- **Friendly & Time-Aware**: Warm emoji-friendly assistant that uses `IST` (never `Asia/Kolkata`), checks in on **breakfast**, **lunch**, **dinner**, and **sleep**, and sends scheduled greetings with live weather.
- **PocketFlow Multi-Tool Agent Loop**: Hybrid ReAct JSON loop (`PrepareAgentNode -> ThinkNode <-> ExecuteToolNode -> SaveAgentReplyNode`) supporting up to **5 tool steps**, live Telegram status updates, lenient JSON repair retries, and `AI_MODELS` fallback on `429` rate limits.
- **Zero-Extra-Key Tool Suite (`juli/tools/`)**:
  - **Web search & reader**: DuckDuckGo (`ddgs`) + SSRF-safe HTML/plain-text webpage reader (capped at 6,000 chars)
  - **Weather & time**: Open-Meteo current weather, 3-day forecast (high/low, rain probability), UV index, US AQI/PM2.5, and local time lookup
  - **News & stocks**: Google News RSS + `yfinance` for Indian (`.NS` / `.BO`) and global tickers
  - **Personal memory**: SQLite notes, to-dos, and long-term **facts** (survive `/clear`, viewable via `/memory`)
  - **Reminders & cron scheduler**: One-time, `daily`, `weekdays`, `weekly`, and full **5-field cron expressions** (`IST`) — both plain reminders and scheduled AI/tool tasks
  - **External apps via webhooks**: Named n8n / Make / Zapier actions (`post_tweet`, `send_whatsapp`, `send_email`, etc.) configured in gitignored `webhooks.json` (template: `webhooks.example.json`) with `${ENV_VAR}` placeholders
- **Silent Interest & Personality Monitoring**:
  - Completely behind the scenes (no Q&A, no `/profile` command — manage anytime by chatting with Juli)
  - Background batch analyzer runs after every **5 new messages** or idle gap (never slows down live replies), capturing every topic, interest, place, or event mentioned even once, plus subtle personality traits
  - **24/7 Proactive Watcher**: checks every **3 hours** (configurable) for fresh matching news/events, deduplicates via SQLite `seen_alerts`, and caps at **3 fresh alerts per cycle**
- **Safety & Hygiene**:
  - Inline Telegram confirmation buttons (`✅ Confirm` / `❌ Cancel`, 10-min expiry) before deletes and **all** external webhook actions
  - Optional `ALLOWED_CHAT_IDS` allowlist for personal tools, webhooks, and monitoring
  - `httpx` / `httpcore` loggers raised to `WARNING` so Telegram bot tokens are never written to logs

## Project Structure

```text
run.py                    # Entry point & command/callback wiring
webhooks.example.json     # Template for n8n/Make/Zapier webhook actions
juli/
  config.py               # Environment config & BotConfig
  time_utils.py           # IST formatting, care prompts, recurring/cron math
  memory.py               # SQLite store (chats, notes, todos, facts, reminders, interests, confirmations)
  llm.py                  # OpenRouter client with AI_MODELS fallback & 429 backoff
  flows.py                # PocketFlow agent loop, greeting flow & silent analyzer flow
  monitor.py              # Silent interest analysis & 24/7 deduplicated proactive alerts
  handlers.py             # Telegram commands, inline confirmations & live status updates
  scheduler.py            # Background loop for greetings, reminders/cron, idle analysis & alerts
  tools/
    registry.py           # ToolSpec, ToolContext, ToolRegistry
    web.py                # DuckDuckGo search & SSRF-safe webpage reader
    weather.py            # Open-Meteo current + forecast + UV + AQI & local time
    news_stocks.py        # Google News RSS & yfinance stock quotes
    personal.py           # Notes, to-dos & long-term facts
    reminders.py          # One-time, recurring & cron reminders/AI tasks
    interests.py          # Conversational control over silently tracked interests
    webhooks.py           # Named n8n/Make/Zapier external app triggers
tests/
  test_bot.py             # Unit tests
```

## Setup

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

## Telegram Commands

- `/start` — Meet Juli & enable daily weather greetings
- `/greet` — Trigger a time-aware greeting with weather right now
- `/weather [city]` — Current weather, 3-day forecast, UV & air quality
- `/setcity <city>` — Change your default city
- `/greetings on|off` — Enable or pause daily greetings
- `/memory [delete <id>]` — View or remove saved long-term facts
- `/notes` — List saved notes
- `/todos` — List active to-dos
- `/reminders` — List reminders & scheduled cron tasks
- `/hooks` — List configured external app webhook actions
- `/clear` — Clear chat history (saved long-term facts remain)
- `/help` — Show available commands

## Running Tests

```bash
python -m unittest discover -s tests -v
```