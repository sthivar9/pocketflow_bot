# Juli (`pocketflow_bot`)

**Juli** is a friendly, time-aware AI assistant Telegram bot built with [PocketFlow](https://github.com/The-Pocket/PocketFlow), powered by the OpenAI-compatible [OpenRouter API](https://openrouter.ai/api/v1), with persistent SQLite memory and live weather updates via [Open-Meteo](https://open-meteo.com/) (free, no API key required).

## Role & Features

- **Time-aware conversations**: Juli always knows your local time and naturally checks in on you:
  - **Morning** — reminds/checks about **breakfast**
  - **Afternoon** — confirms whether you've had **lunch**
  - **Evening** — asks about your day and **dinner**
  - **Night** — checks on **dinner** and gently reminds you to **go to bed / sleep**
- **Scheduled weather greetings**: Messages you in the morning (`08:00`), afternoon (`13:00`), evening (`18:00`), and night (`22:00`) in your timezone (default `Asia/Kolkata`) with live weather.
- **Persistent memory**: Stores chat history and greeting preferences per chat in SQLite.
- **Modular PocketFlow architecture**:
  - Chat flow: `LoadHistoryNode >> CallLLMNode >> SaveReplyNode`
  - Greeting flow: `FetchWeatherNode >> GenerateGreetingNode` (with built-in fallback if the LLM is rate-limited)

## Project Structure

```text
run.py               # Entry point (wires config, memory, LLM, handlers, scheduler)
juli/
  config.py          # Environment configuration & BotConfig dataclass
  time_utils.py      # Timezone helpers, period detection, meal/sleep care prompts
  memory.py          # SQLite conversation history & subscriber preferences
  weather.py         # Open-Meteo live weather fetcher
  llm.py             # OpenAI-compatible OpenRouter client wrapper
  flows.py           # PocketFlow chat and greeting pipelines
  handlers.py        # Telegram command & message handlers
  scheduler.py       # Background scheduler for daily weather greetings
tests/
  test_bot.py        # Unit tests
```

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/sthivar9/pocketflow_bot.git
   cd pocketflow_bot
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and fill in your keys:
   ```bash
   cp .env.example .env
   ```
   Required:
   - `BOT_TOKEN` — Telegram bot token from [@BotFather](https://t.me/BotFather)
   - `AI_API_KEY` — API key for `https://openrouter.ai/api/v1`

   Optional:
   - `AI_BASE_URL` — Defaults to `https://openrouter.ai/api/v1`
   - `AI_MODEL` — Defaults to `openrouter/free`
   - `WEATHER_CITY` — Default city for weather greetings (default: `New Delhi`)
   - `USER_TIMEZONE` — IANA timezone for greetings & time awareness (default: `Asia/Kolkata`)
   - `GREETING_CHAT_ID` — Optional chat ID to auto-subscribe on startup
   - `MORNING_TIME`, `AFTERNOON_TIME`, `EVENING_TIME`, `NIGHT_TIME` — 24-hour `HH:MM` schedule
   - `MAX_HISTORY_MESSAGES` — Past messages sent as context (default: `20`)
   - `SYSTEM_PROMPT` — Customize Juli's personality
   - `DB_PATH` — Path to SQLite database (default: `data/conversations.db`)

5. Run Juli:
   ```bash
   python run.py
   ```

## Telegram Commands

- `/start` — Meet Juli and enable daily weather greetings
- `/greet` — Trigger a time-aware greeting with live weather right now
- `/weather [city]` — Check current weather for your saved city (or another city)
- `/setcity <city>` — Change your default city for weather greetings
- `/greetings on|off` — Enable or pause scheduled greetings
- `/clear` — Clear saved conversation history for this chat
- `/help` — Show available commands
- Any text message — Chat directly with Juli (she adapts to your local time!)

## Running Tests

```bash
python -m unittest discover -s tests -v
```