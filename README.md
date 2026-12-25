# Juli (`pocketflow_bot`)

**Juli** is a friendly AI assistant Telegram bot built with [PocketFlow](https://github.com/The-Pocket/PocketFlow), powered by the OpenAI-compatible [OpenRouter API](https://openrouter.ai/api/v1), with persistent SQLite memory and live weather updates via [Open-Meteo](https://open-meteo.com/) (free, no API key required).

## Role & Features

- **Name**: Juli
- **Scheduled greetings**: Messages you on Telegram in the **morning** (`08:00`), **afternoon** (`13:00`), **evening** (`18:00`), and **night** (`22:00`) in your configured timezone (default `Asia/Kolkata`).
- **Live weather in greetings**: Fetches current weather for your saved city and weaves it naturally into every greeting.
- **Friendly AI chat**: Remembers conversation context per chat using SQLite.
- **Real PocketFlow graphs**:
  - Chat: `LoadHistoryNode >> CallLLMNode >> SaveReplyNode`
  - Greetings: `FetchWeatherNode >> GenerateGreetingNode` (with built-in fallback greeting if the LLM is rate-limited)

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
   - `USER_TIMEZONE` — IANA timezone for greetings (default: `Asia/Kolkata`)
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
- `/greet` — Trigger a greeting with live weather right now
- `/weather [city]` — Check current weather for your saved city (or another city)
- `/setcity <city>` — Change your default city for weather greetings
- `/greetings on|off` — Enable or pause scheduled greetings
- `/clear` — Clear saved conversation history for this chat
- `/help` — Show available commands
- Any text message — Chat directly with Juli

## Running Tests

```bash
python -m unittest discover -s tests -v
```