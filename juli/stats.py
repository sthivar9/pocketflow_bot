from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class BotStats:
    """Thread-safe runtime metrics exposed via the admin /status command."""

    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    total_messages: int = 0
    llm_calls: int = 0
    llm_fallbacks: int = 0
    llm_failures: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    last_llm_success_at: datetime | None = None
    last_llm_model: str = ""
    tool_successes: int = 0
    tool_failures: int = 0
    turn_durations_ms: deque[float] = field(default_factory=lambda: deque(maxlen=50))
    last_scheduler_heartbeat: datetime | None = None
    scheduler_running_jobs: int = 0
    last_monitor_run: datetime | None = None
    last_monitor_alerts: int = 0
    last_backup_at: datetime | None = None
    last_backup_path: str = ""
    consecutive_backup_failures: int = 0
    last_cloud_backup_at: datetime | None = None
    last_cloud_backup_bytes: int = 0
    last_cloud_backup_status: str = "off"
    last_cloud_backup_dbs: str = ""
    consecutive_cloud_backup_failures: int = 0
    last_cloud_restore_at: datetime | None = None
    last_error: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_message(self) -> None:
        with self._lock:
            self.total_messages += 1

    def record_llm_call(
        self,
        *,
        fallback_used: bool = False,
        failed: bool = False,
        error: str = "",
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.llm_calls += 1
            self.llm_prompt_tokens += max(0, int(prompt_tokens or 0))
            self.llm_completion_tokens += max(0, int(completion_tokens or 0))
            if fallback_used:
                self.llm_fallbacks += 1
            if failed:
                self.llm_failures += 1
                if error:
                    self.last_error = error[:200]
            else:
                self.last_llm_success_at = datetime.now(timezone.utc)
                if model:
                    self.last_llm_model = model

    def record_tool_result(self, *, ok: bool) -> None:
        with self._lock:
            if ok:
                self.tool_successes += 1
            else:
                self.tool_failures += 1

    def record_turn_duration(self, duration_ms: float) -> None:
        with self._lock:
            self.turn_durations_ms.append(max(0.0, duration_ms))

    def record_scheduler_heartbeat(self, *, running_jobs: int = 0) -> None:
        with self._lock:
            self.last_scheduler_heartbeat = datetime.now(timezone.utc)
            self.scheduler_running_jobs = max(0, running_jobs)

    def record_monitor_run(self, alerts_sent: int) -> None:
        with self._lock:
            self.last_monitor_run = datetime.now(timezone.utc)
            self.last_monitor_alerts = alerts_sent

    def record_backup(self, path: str) -> None:
        with self._lock:
            self.last_backup_at = datetime.now(timezone.utc)
            self.last_backup_path = path
            self.consecutive_backup_failures = 0

    def record_backup_failure(self, error: str) -> None:
        with self._lock:
            self.consecutive_backup_failures += 1
            self.last_error = f"backup: {error}"[:200]

    def record_cloud_backup(
        self,
        status: str,
        *,
        stored_bytes: int = 0,
        uploaded_dbs: tuple[str, ...] = (),
        error: str = "",
    ) -> None:
        with self._lock:
            self.last_cloud_backup_status = status
            if status == "ok":
                self.last_cloud_backup_at = datetime.now(timezone.utc)
                self.last_cloud_backup_bytes = max(0, int(stored_bytes))
                self.last_cloud_backup_dbs = ",".join(uploaded_dbs)
                self.consecutive_cloud_backup_failures = 0
            elif status == "skipped_unchanged":
                self.consecutive_cloud_backup_failures = 0
            elif status in {"failed", "blocked_empty"}:
                self.consecutive_cloud_backup_failures += 1
                if error:
                    self.last_error = f"cloud_backup: {error}"[:200]

    def record_cloud_restore(self) -> None:
        with self._lock:
            self.last_cloud_restore_at = datetime.now(timezone.utc)

    def record_error(self, message: str) -> None:
        with self._lock:
            self.last_error = message[:200]

    def snapshot(self) -> dict:
        with self._lock:
            now = datetime.now(timezone.utc)
            uptime_seconds = int((now - self.started_at).total_seconds())
            durations = list(self.turn_durations_ms)
            avg_turn_ms = round(sum(durations) / len(durations), 1) if durations else 0.0
            last_turn_ms = round(durations[-1], 1) if durations else 0.0
            backup_age_seconds = (
                int((now - self.last_backup_at).total_seconds())
                if self.last_backup_at
                else None
            )
            cloud_backup_age_seconds = (
                int((now - self.last_cloud_backup_at).total_seconds())
                if self.last_cloud_backup_at
                else None
            )
            return {
                "instance_id": self.instance_id,
                "started_at": self.started_at,
                "uptime_seconds": max(0, uptime_seconds),
                "total_messages": self.total_messages,
                "llm_calls": self.llm_calls,
                "llm_fallbacks": self.llm_fallbacks,
                "llm_failures": self.llm_failures,
                "llm_prompt_tokens": self.llm_prompt_tokens,
                "llm_completion_tokens": self.llm_completion_tokens,
                "last_llm_success_at": self.last_llm_success_at,
                "last_llm_model": self.last_llm_model,
                "tool_successes": self.tool_successes,
                "tool_failures": self.tool_failures,
                "avg_turn_ms": avg_turn_ms,
                "last_turn_ms": last_turn_ms,
                "last_scheduler_heartbeat": self.last_scheduler_heartbeat,
                "scheduler_running_jobs": self.scheduler_running_jobs,
                "last_monitor_run": self.last_monitor_run,
                "last_monitor_alerts": self.last_monitor_alerts,
                "last_backup_at": self.last_backup_at,
                "last_backup_path": self.last_backup_path,
                "backup_age_seconds": backup_age_seconds,
                "consecutive_backup_failures": self.consecutive_backup_failures,
                "last_cloud_backup_at": self.last_cloud_backup_at,
                "last_cloud_backup_bytes": self.last_cloud_backup_bytes,
                "last_cloud_backup_status": self.last_cloud_backup_status,
                "last_cloud_backup_dbs": self.last_cloud_backup_dbs,
                "cloud_backup_age_seconds": cloud_backup_age_seconds,
                "consecutive_cloud_backup_failures": self.consecutive_cloud_backup_failures,
                "last_cloud_restore_at": self.last_cloud_restore_at,
                "last_error": self.last_error,
            }
