# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    DB_PATH=/app/data/conversations.db \
    WEBHOOKS_CONFIG_PATH=/app/webhooks.json

RUN groupadd --system juli && useradd --system --gid juli --create-home juli

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY juli ./juli
COPY run.py ./run.py
COPY scripts ./scripts
COPY webhooks.example.json ./webhooks.example.json

RUN mkdir -p /app/data/backups && chown -R juli:juli /app

USER juli

HEALTHCHECK --interval=60s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import os, pathlib, sqlite3; p = pathlib.Path(os.getenv('DB_PATH', '/app/data/conversations.db')); assert p.parent.exists(); conn = sqlite3.connect(p) if p.exists() else None; conn and conn.execute('SELECT 1').fetchone(); conn and conn.close()" || exit 1

CMD ["python", "run.py"]
