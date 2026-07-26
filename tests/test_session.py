"""Tests for src.session — registry, history window+summary, TTL, concurrency."""

import asyncio
import time

import pytest

from src.config import AppConfig
from src.session import SessionManager


def _config(**session_overrides):
    c = AppConfig(backend="ollama")
    for k, v in session_overrides.items():
        setattr(c.session, k, v)
    return c


class TestRegistry:
    async def test_get_or_create_is_stable_per_key(self):
        sm = SessionManager(config=_config())
        a1 = await sm.get_or_create("u1", "s1")
        a2 = await sm.get_or_create("u1", "s1")
        b = await sm.get_or_create("u1", "s2")
        assert a1 is a2
        assert a1 is not b
        assert sm.active_sessions == 2

    async def test_distinct_users_isolated(self):
        sm = SessionManager(config=_config())
        a = await sm.get_or_create("alice", "s1")
        b = await sm.get_or_create("bob", "s1")
        assert a is not b

    async def test_end_session_removes(self):
        sm = SessionManager(config=_config())
        await sm.get_or_create("u1", "s1")
        assert await sm.end_session("u1", "s1") is True
        assert sm.active_sessions == 0
        assert await sm.end_session("u1", "s1") is False


class TestTTL:
    async def test_expired_sessions_evicted(self):
        sm = SessionManager(config=_config(ttl_seconds=1))
        state = await sm.get_or_create("u1", "s1")
        state.last_active = time.time() - 5  # pretend it went idle
        removed = await sm.sweep()
        assert removed == 1
        assert sm.active_sessions == 0

    async def test_ttl_zero_disables_eviction(self):
        sm = SessionManager(config=_config(ttl_seconds=0))
        state = await sm.get_or_create("u1", "s1")
        state.last_active = time.time() - 99999
        assert await sm.sweep() == 0


class TestHistory:
    async def test_window_and_summary_rendered(self):
        from src.models import ChatTurn

        sm = SessionManager(config=_config(max_turns_in_window=2, max_history_tokens=100000))
        state = await sm.get_or_create("u1", "s1")
        state.running_summary = "Earlier: talked about crashes."
        state.turns = [ChatTurn(user=f"q{i}", assistant=f"a{i}") for i in range(4)]
        text = sm.build_history_text(state)
        assert "Earlier: talked about crashes." in text
        # only the last 2 turns are verbatim
        assert "q3" in text and "q2" in text
        assert "q0" not in text

    async def test_token_budget_trims_oldest_window_turns(self):
        from src.models import ChatTurn

        sm = SessionManager(config=_config(max_turns_in_window=5, max_history_tokens=10))
        state = await sm.get_or_create("u1", "s1")
        state.turns = [ChatTurn(user="x" * 200, assistant="y" * 200) for _ in range(5)]
        text = sm.build_history_text(state)
        # Budget is tiny, so most/all verbatim turns get trimmed away.
        assert len(text) < 2000


class TestSummarization:
    async def test_overflow_turns_summarized(self):
        from src.models import ChatTurn

        calls = {}

        async def fake_summarizer(running_summary, older):
            calls["older"] = older
            return "SUMMARY of older turns"

        sm = SessionManager(
            config=_config(max_turns_in_window=2, summarize_after_turns=3),
            summarizer=fake_summarizer,
        )
        state = await sm.get_or_create("u1", "s1")
        for i in range(4):  # exceeds summarize_after_turns
            await sm.append_turn(state, f"q{i}", f"a{i}")

        assert state.running_summary == "SUMMARY of older turns"
        # window kept verbatim (2), older folded in
        assert len(state.turns) == 2
        assert all(isinstance(t, ChatTurn) for t in state.turns)
        assert len(calls["older"]) >= 1


class TestConcurrency:
    async def test_locks_are_per_session(self):
        sm = SessionManager(config=_config())
        await sm.get_or_create("u1", "s1")
        await sm.get_or_create("u1", "s2")
        assert sm.lock_for("u1", "s1") is not sm.lock_for("u1", "s2")
        assert sm.lock_for("u1", "s1") is sm.lock_for("u1", "s1")

    async def test_concurrent_get_or_create_different_keys(self):
        sm = SessionManager(config=_config())
        results = await asyncio.gather(
            *[sm.get_or_create(f"u{i}", "s") for i in range(20)]
        )
        assert len({id(r) for r in results}) == 20
        assert sm.active_sessions == 20
