# pocketflow_bot

A friendly AI assistant Telegram bot built with [PocketFlow](https://github.com/The-Pocket/PocketFlow), powered by the OpenAI-compatible [AI/ML API](https://api.aimlapi.com/v1), with persistent conversation memory stored in SQLite.

## Features

- Natural conversation on Telegram with a friendly assistant persona
- Powered by `https://api.aimlapi.com/v1` (OpenAI-compatible, easy to swap models)
- Persistent per-chat conversation history in SQLite
- Real PocketFlow node pipeline: `LoadHistoryNode >> CallLLMNode >> SaveReplyNode`
- Non-blocking async handling with typing indicators and automatic long-reply splitting

## Architecture

```text
Telegram User Message
  └─▶ run.py: handle_message()
        └─▶ PocketFlow (flow.py)
              ├─▶ LoadHistoryNode   → reads recent messages from SQLite (memory.py)
              ├─▶ CallLLMNode       → calls AI/ML API chat completions (llm.py)
              └─▶ SaveReplyNode     → saves user message + reply to SQLite
        └─▶ reply_text() (auto-split at 4096 chars)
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

4. Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   cp .env.example .env
   ```
   Required variables:
   - `BOT_TOKEN` — Telegram bot token from [@BotFather](https://t.me/BotFather)
   - `AI_API_KEY` — API key for `https://api.aimlapi.com/v1`

   Optional variables:
   - `AI_BASE_URL` — Defaults to `https://api.aimlapi.com/v1`
   - `AI_MODEL` — Defaults to `gpt-4o-mini`
   - `MAX_HISTORY_MESSAGES` — Number of past messages sent as context (default: `20`)
   - `SYSTEM_PROMPT` — Customize the assistant's tone and behavior
   - `DB_PATH` — Path to the SQLite database file (default: `data/conversations.db`)

5. Run the bot:
   ```bash
   python run.py
   ```

## Telegram Commands

- `/start` — Welcome message
- `/help` — Show available commands
- `/clear` — Clear saved conversation history for the current chat
- Any text message — Chat directly with the AI assistant

## Running Tests

```bash
python -m unittest discover -s tests
```