"""Tests for server.py — SSE streaming over an injected fake pipeline.

Uses httpx's ASGI transport so no real model/network is needed. The pipeline is
injected, so the app's lifespan model-building is skipped.
"""

import asyncio

import httpx
import pytest

from server import build_app


class _FakeSessionManager:
    def __init__(self):
        self.active_sessions = 0
        self.ended = []

    async def end_session(self, user_id, session_id):
        self.ended.append((user_id, session_id))
        return True


class _FakePipeline:
    def __init__(self, tokens=None, delay=0.0):
        self.tokens = tokens or ["Hello ", "world"]
        self.delay = delay
        self.calls = []
        self.session_manager = _FakeSessionManager()

    async def chat(self, query, user_id, session_id, request_id=""):
        self.calls.append((user_id, session_id, query))
        for tok in self.tokens:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield tok


def _client(pipeline):
    app = build_app(pipeline=pipeline)
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def _collect_sse(client, payload):
    body = ""
    async with client.stream("POST", "/chat", json=payload) as resp:
        assert resp.status_code == 200
        async for chunk in resp.aiter_text():
            body += chunk
    return body


class TestChatEndpoint:
    async def test_streams_tokens_and_done(self):
        pipeline = _FakePipeline(tokens=["The app ", "crashes."])
        async with _client(pipeline) as client:
            body = await _collect_sse(
                client, {"user_id": "u1", "session_id": "s1", "query": "why?"}
            )
        assert "The app " in body
        assert "crashes." in body
        assert "done" in body
        assert pipeline.calls == [("u1", "s1", "why?")]

    async def test_health(self):
        pipeline = _FakePipeline()
        async with _client(pipeline) as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    async def test_end_session(self):
        pipeline = _FakePipeline()
        async with _client(pipeline) as client:
            resp = await client.delete("/sessions/u1/s1")
        assert resp.json() == {"ended": True}
        assert pipeline.session_manager.ended == [("u1", "s1")]


def _parse_sse(raw: str) -> str:
    """Spec-correct SSE reassembly: strip exactly one space after ``data:`` and
    rejoin multi-line data fields with a newline."""
    out, data_lines = [], []
    for line in raw.split("\n"):
        line = line.rstrip("\r")
        if line.startswith("data:"):
            value = line[5:]
            out_value = value[1:] if value.startswith(" ") else value
            data_lines.append(out_value)
        elif line == "":
            if data_lines:
                out.append("\n".join(data_lines))
                data_lines = []
    return "".join(e for e in out if e != "")


class TestSSEFidelity:
    """Citations depend on exact whitespace (`text [id]`) and newlines (the
    `> "quote"` blockquote lines), so the transport must not alter a byte."""

    async def test_tokens_survive_transport_byte_for_byte(self):
        chunks = [
            "Users report crashes.",
            " [rec-001]",                              # leading space
            '\n> "the app just crashes" — rec-001',    # newline, quotes, em dash
            "\n\n",                                    # blank line between claims
            "Second claim.",
            " [rec-002]",
        ]
        pipeline = _FakePipeline(tokens=chunks)
        async with _client(pipeline) as client:
            body = await _collect_sse(
                client, {"user_id": "u1", "session_id": "s1", "query": "q"}
            )
        assert _parse_sse(body) == "".join(chunks)


class TestConcurrency:
    async def test_two_sessions_served_concurrently(self):
        # Each request streams slowly; two concurrent requests should both
        # complete and both be recorded (the async server handles them in parallel).
        pipeline = _FakePipeline(tokens=["a", "b", "c"], delay=0.02)
        async with _client(pipeline) as client:
            bodies = await asyncio.gather(
                _collect_sse(client, {"user_id": "u1", "session_id": "s1", "query": "q1"}),
                _collect_sse(client, {"user_id": "u2", "session_id": "s2", "query": "q2"}),
            )
        assert all("done" in b for b in bodies)
        assert {c[0] for c in pipeline.calls} == {"u1", "u2"}
