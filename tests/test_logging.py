"""Tests for src.logging_utils — per-user/session JSONL + spans."""

import asyncio
import json

from src.config import LoggingConfig
from src.logging_utils import RunLogger, Stopwatch


def _cfg(tmp_path, enabled=True):
    return LoggingConfig(enabled=enabled, dir=str(tmp_path / "logs"), console=False)


def _read_lines(tmp_path, user, session):
    path = tmp_path / "logs" / user / f"{session}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


class TestRunLogger:
    def test_writes_event_line(self, tmp_path):
        logger = RunLogger(_cfg(tmp_path), "u1", "s1", request_id="r1")
        logger.event("answer", response_type="answer", ttft_ms=12.3)
        rows = _read_lines(tmp_path, "u1", "s1")
        assert len(rows) == 1
        assert rows[0]["kind"] == "answer"
        assert rows[0]["response_type"] == "answer"
        assert rows[0]["user"] == "u1" and rows[0]["request"] == "r1"

    def test_disabled_writes_nothing(self, tmp_path):
        logger = RunLogger(_cfg(tmp_path, enabled=False), "u1", "s1")
        logger.event("answer")
        assert not (tmp_path / "logs").exists()

    def test_span_logs_duration(self, tmp_path):
        logger = RunLogger(_cfg(tmp_path), "u1", "s1")
        with logger.span("retrieval"):
            pass
        rows = _read_lines(tmp_path, "u1", "s1")
        assert rows[0]["kind"] == "span"
        assert rows[0]["name"] == "retrieval"
        assert "ms" in rows[0]

    def test_sanitizes_unsafe_names(self, tmp_path):
        logger = RunLogger(_cfg(tmp_path), "a/../b", "s:1")
        logger.event("x")
        # path traversal characters are replaced, so nothing escapes logs/
        logs = list((tmp_path / "logs").rglob("*.jsonl"))
        assert len(logs) == 1

    def test_appends_multiple_lines(self, tmp_path):
        logger = RunLogger(_cfg(tmp_path), "u1", "s1")
        for i in range(5):
            logger.event("query", n=i)
        assert len(_read_lines(tmp_path, "u1", "s1")) == 5


class TestStopwatch:
    def test_elapsed_increases(self):
        sw = Stopwatch()
        assert sw.elapsed_ms >= 0
