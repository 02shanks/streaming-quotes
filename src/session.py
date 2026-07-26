"""Multi-turn, concurrent, multi-user session memory (requirement 1).

``SessionManager`` keeps one ``SessionState`` per ``(user_id, session_id)`` in
memory. Design goals:

- **Concurrency**: a global lock guards the registry; each session has its own
  ``asyncio.Lock`` so different users/sessions run fully in parallel while
  concurrent requests to the *same* session serialize (they mutate shared
  history). The pipeline holds the per-session lock only around a single turn.
- **Bounded long chats**: recent turns are kept verbatim (a rolling window);
  once the conversation grows past ``summarize_after_turns``, older turns are
  folded into a compact ``running_summary`` via a pluggable summarizer, so the
  prompt history never grows without bound (also capped by ``max_history_tokens``).
- **Flush after a session is over**: idle sessions past ``ttl_seconds`` are
  evicted (lazily on access, or via ``sweep()``), freeing memory.

The in-memory store is fronted by a small seam (``get``/``set``/``delete``/
``keys``) so a Redis/db-backed store could replace it without touching the
manager's policy logic.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Optional

from src.config import AppConfig, SessionConfig, load_config
from src.models import ChatTurn, SessionState

# summarizer(running_summary, older_turns) -> new running summary
Summarizer = Callable[[str, list[ChatTurn]], Awaitable[str]]


def _estimate_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))


class SessionManager:
    def __init__(
        self,
        config: AppConfig | None = None,
        summarizer: Summarizer | None = None,
    ):
        self.config = config or load_config()
        self.cfg: SessionConfig = self.config.session
        self._summarizer = summarizer
        self._store: dict[tuple[str, str], SessionState] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    # -- registry --------------------------------------------------------------

    async def get_or_create(self, user_id: str, session_id: str) -> SessionState:
        """Return the session, creating it if needed. Evicts idle sessions first."""
        key = (user_id, session_id)
        async with self._guard:
            self._evict_expired_locked()
            state = self._store.get(key)
            if state is None:
                state = SessionState(user_id=user_id, session_id=session_id)
                self._store[key] = state
                self._locks[key] = asyncio.Lock()
            state.touch()
            return state

    def lock_for(self, user_id: str, session_id: str) -> asyncio.Lock:
        """The per-session lock (created in get_or_create)."""
        return self._locks[(user_id, session_id)]

    async def end_session(self, user_id: str, session_id: str) -> bool:
        """Flush a session immediately (e.g. client disconnected / said 'bye')."""
        key = (user_id, session_id)
        async with self._guard:
            self._locks.pop(key, None)
            return self._store.pop(key, None) is not None

    async def sweep(self) -> int:
        """Evict all expired sessions; returns how many were removed."""
        async with self._guard:
            return self._evict_expired_locked()

    def _evict_expired_locked(self) -> int:
        if self.cfg.ttl_seconds <= 0:
            return 0
        now = time.time()
        expired = [
            key
            for key, state in self._store.items()
            if now - state.last_active > self.cfg.ttl_seconds
        ]
        for key in expired:
            self._store.pop(key, None)
            self._locks.pop(key, None)
        return len(expired)

    @property
    def active_sessions(self) -> int:
        return len(self._store)

    # -- history ---------------------------------------------------------------

    def build_history_text(self, state: SessionState) -> str:
        """Render the history the model should see: running summary + window.

        Uses the last ``max_turns_in_window`` turns verbatim, prefixed by the
        running summary, and trims oldest verbatim turns if the whole thing
        exceeds ``max_history_tokens``.
        """
        window = state.turns[-self.cfg.max_turns_in_window :]
        parts: list[str] = []
        if state.running_summary:
            parts.append(f"Summary of earlier conversation:\n{state.running_summary}")

        turn_lines = [
            f"User: {t.user}\nAssistant: {t.assistant}".strip() for t in window
        ]

        # Token budget: drop oldest verbatim turns until under budget.
        while turn_lines:
            candidate = "\n\n".join(parts + ["\n\n".join(turn_lines)])
            if _estimate_tokens(candidate) <= self.cfg.max_history_tokens:
                break
            turn_lines.pop(0)

        if turn_lines:
            parts.append("\n\n".join(turn_lines))
        return "\n\n".join(parts).strip()

    async def append_turn(self, state: SessionState, user: str, assistant: str) -> None:
        """Record a completed turn and roll old turns into the summary if needed."""
        state.turns.append(ChatTurn(user=user, assistant=assistant))
        state.touch()
        await self._maybe_summarize(state)

    async def _maybe_summarize(self, state: SessionState) -> None:
        """When the log grows past the threshold, summarize the overflow turns."""
        overflow = len(state.turns) - self.cfg.summarize_after_turns
        if overflow <= 0 or self._summarizer is None:
            return
        # Keep the window verbatim; summarize everything older than the window.
        keep = self.cfg.max_turns_in_window
        older = state.turns[:-keep] if keep > 0 else list(state.turns)
        if not older:
            return
        new_summary = await self._summarizer(state.running_summary, older)
        state.running_summary = (new_summary or state.running_summary).strip()
        state.turns = state.turns[-keep:] if keep > 0 else []
