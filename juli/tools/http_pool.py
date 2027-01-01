"""Shared HTTP client factory (O5): one keep-alive pool per calling thread.

Each tool previously created and closed its own ``httpx.Client`` on every call,
paying a TCP + TLS handshake each time. httpx clients are not safe to share
across threads, so we keep one connection-pooled client per thread, keyed by
the client options that must match (timeout, redirects, headers).
"""

from __future__ import annotations

import atexit
import threading

import httpx

from juli.tools.security import make_http_timeout

_thread_local = threading.local()
_clients_lock = threading.Lock()
_all_clients: list[httpx.Client] = []


def _timeout_key(timeout: httpx.Timeout | float | None) -> tuple:
    if timeout is None:
        return ("default",)
    if isinstance(timeout, httpx.Timeout):
        return ("timeout", timeout.connect, timeout.read, timeout.write, timeout.pool)
    return ("float", float(timeout))


def get_http_client(
    *,
    timeout: httpx.Timeout | float | None = None,
    follow_redirects: bool = False,
    headers: dict[str, str] | None = None,
) -> httpx.Client:
    """Return a reusable per-thread httpx.Client matching the requested options."""
    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    cache_key = (
        _timeout_key(active_timeout),
        bool(follow_redirects),
        tuple(sorted((headers or {}).items())),
    )
    cache: dict[tuple, httpx.Client] = getattr(_thread_local, "clients", {})
    client = cache.get(cache_key)
    if client is None or client.is_closed:
        client = httpx.Client(
            timeout=active_timeout,
            follow_redirects=follow_redirects,
            headers=headers,
        )
        cache[cache_key] = client
        _thread_local.clients = cache
        with _clients_lock:
            _all_clients.append(client)
    return client


def _close_all_clients() -> None:
    with _clients_lock:
        clients = list(_all_clients)
        _all_clients.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass


def close_all_clients() -> None:
    """Close every shared client (called alongside LLM client shutdown)."""
    _close_all_clients()
    if hasattr(_thread_local, "clients"):
        del _thread_local.clients


atexit.register(_close_all_clients)
