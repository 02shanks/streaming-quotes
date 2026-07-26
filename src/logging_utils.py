"""Per-user / per-session structured logging with timing spans (requirement 7).

Every query writes a JSON-lines record under ``<logging.dir>/<user>/<session>.jsonl``
so you can reconstruct, for any session, exactly what happened: what was
retrieved (per-stage counts + latency), the LLM's time-to-first-token and total
generation time, and how citation validation went (ids kept vs. dropped, quotes
verified vs. not).

A ``RunLogger`` is bound to one (user, session) and is created per request, so
it carries no shared mutable state. Writes to a session file are guarded by a
per-path lock so concurrent requests to the same session don't interleave.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.config import LoggingConfig

_FILE_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _file_lock(path: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[path] = lock
        return lock


def _safe(name: str) -> str:
    return _SAFE.sub("_", name or "unknown")[:120] or "unknown"


class Stopwatch:
    """Minimal monotonic timer. ``elapsed_ms`` is read at any point."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 1)


class RunLogger:
    """Structured logger bound to a single (user_id, session_id)."""

    def __init__(
        self,
        config: LoggingConfig,
        user_id: str,
        session_id: str,
        request_id: str = "",
    ):
        self.enabled = config.enabled
        self.console = config.console
        self.user_id = user_id
        self.session_id = session_id
        self.request_id = request_id
        self._path: Path | None = None
        if self.enabled:
            base = Path(config.dir) / _safe(user_id)
            base.mkdir(parents=True, exist_ok=True)
            self._path = base / f"{_safe(session_id)}.jsonl"

    def event(self, kind: str, **fields: Any) -> None:
        """Append one structured event line."""
        if not self.enabled or self._path is None:
            return
        record = {
            "ts": round(time.time(), 3),
            "user": self.user_id,
            "session": self.session_id,
            "request": self.request_id,
            "kind": kind,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        lock = _file_lock(str(self._path))
        with lock:
            with open(self._path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        if self.console:
            self._console(kind, fields)

    def _console(self, kind: str, fields: dict) -> None:
        # A terse one-liner to stderr for live visibility (never breaks on unicode).
        summary = " ".join(f"{k}={fields[k]}" for k in list(fields)[:6])
        try:
            print(f"[{self.user_id}/{self.session_id}] {kind} {summary}", file=sys.stderr)
        except Exception:  # pragma: no cover - console encoding fallback
            pass

    @contextmanager
    def span(self, name: str):
        """Time a block; logs ``{kind: "span", name, ms}`` on exit."""
        sw = Stopwatch()
        try:
            yield sw
        finally:
            self.event("span", name=name, ms=sw.elapsed_ms)
