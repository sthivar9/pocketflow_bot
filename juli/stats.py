from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class BotStats:
    """Thread-safe runtime metrics exposed via the admin /status command."""

    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    total_messages: int = 0
    llm_calls: int = 0
    llm_fallbacks: int = 0
    llm_failures: int = 0
    last_monitor_run: datetime | None = None
    last_monitor_alerts: int = 0
    last_backup_at: datetime | None = None
    last_backup_path: str = ""
    last_error: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_message(self) -> None:
        with self._lock:
            self.total_messages += 1

    def record_llm_call(self, *, fallback_used: bool = False, failed: bool = False, error: str = "") -> None:
        with self._lock:
            self.llm_calls += 1
            if fallback_used:
                self.llm_fallbacks += 1
            if failed:
                self.llm_failures += 1
                if error:
                    self.last_error = error[:200]

    def record_monitor_run(self, alerts_sent: int) -> None:
        with self._lock:
            self.last_monitor_run = datetime.now(timezone.utc)
            self.last_monitor_alerts = alerts_sent

    def record_backup(self, path: str) -> None:
        with self._lock:
            self.last_backup_at = datetime.now(timezone.utc)
            self.last_backup_path = path

    def record_error(self, message: str) -> None:
        with self._lock:
            self.last_error = message[:200]

    def snapshot(self) -> dict:
        with self._lock:
            uptime_seconds = int((datetime.now(timezone.utc) - self.started_at).total_seconds())
            return {
                "started_at": self.started_at,
                "uptime_seconds": max(0, uptime_seconds),
                "total_messages": self.total_messages,
                "llm_calls": self.llm_calls,
                "llm_fallbacks": self.llm_fallbacks,
                "llm_failures": self.llm_failures,
                "last_monitor_run": self.last_monitor_run,
                "last_monitor_alerts": self.last_monitor_alerts,
                "last_backup_at": self.last_backup_at,
                "last_backup_path": self.last_backup_path,
                "last_error": self.last_error,
            }
