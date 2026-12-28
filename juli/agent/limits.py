from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass
class TurnBudget:
    """Tracks wall-clock deadline for a single agent turn."""

    timeout_seconds: float
    started_monotonic: float = field(default_factory=time.monotonic)

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    def remaining_seconds(self) -> float:
        return max(0.0, self.timeout_seconds - self.elapsed_seconds())

    def expired(self) -> bool:
        return self.elapsed_seconds() >= self.timeout_seconds


def run_with_timeout(fn: Callable[[], T], timeout_seconds: float) -> T:
    """Run a synchronous callable in a worker thread with a hard wall-clock timeout."""
    if timeout_seconds <= 0:
        return fn()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"Operation timed out after {timeout_seconds:.1f}s") from exc
    finally:
        # Don't block waiting for a stuck I/O thread.
        executor.shutdown(wait=False, cancel_futures=True)
