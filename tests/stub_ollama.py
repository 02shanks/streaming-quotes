"""Shared stub Ollama HTTP server used by integration tests.

Speaks the real `/api/embed` + `/api/chat` (NDJSON streaming) protocol over a
real local socket, but with a deterministic keyword-based "embedding model"
and a scripted "chat model" that behaves like a perfectly-compliant citer
(see `_build_stub_answer`). This lets tests exercise the real HTTP client
code in `src/providers/ollama_provider.py` without needing network access to
an actual Ollama daemon or a multi-GB model.
"""

import json
import re

from aiohttp import web
from aiohttp.test_utils import TestServer

KEYWORDS = ["crash", "upload", "photo", "login", "slow", "price", "love", "great"]


def fake_embed(text: str) -> list[float]:
    lowered = text.lower()
    return [1.0 if kw in lowered else 0.0 for kw in KEYWORDS] or [0.0]


def extract_feedback_blocks(prompt: str) -> list[tuple[str, str]]:
    """Pull (feedback_record_id, verbatim_text) pairs out of the user prompt."""
    pattern = re.compile(
        r"feedback_record_id:\s*([0-9a-fA-F-]+)\)\n"
        r"Summary:.*?\n"
        r'Verbatim:\s*"(.*?)"\n',
        re.DOTALL,
    )
    return pattern.findall(prompt)


def build_stub_answer(messages: list[dict]) -> str:
    """Act as a 'perfect' markdown quote-citing model."""
    user_prompt = next(m["content"] for m in messages if m["role"] == "user")
    blocks = extract_feedback_blocks(user_prompt)

    if not blocks:
        return "No relevant feedback found."

    lines = ["Here is what users are saying:", ""]
    for record_id, verbatim in blocks:
        snippet = verbatim.strip()[:60]
        lines.append(f"Users mention an issue [{record_id}]")
        lines.append(f'> "{snippet}" — {record_id}')
        lines.append("")
    return "\n".join(lines)


def build_stub_segmented(messages: list[dict]) -> str:
    """Act as a 'perfect' segmented-JSON citer: one segment per retrieved
    record, each with a real verbatim substring quote."""
    user_prompt = next(m["content"] for m in messages if m["role"] == "user")
    blocks = extract_feedback_blocks(user_prompt)
    segments = [
        {
            "text": f"Users mention an issue about record {i + 1}.",
            "citations": [{"id": record_id, "quote": verbatim.strip()[:60]}],
        }
        for i, (record_id, verbatim) in enumerate(blocks)
    ]
    return json.dumps(
        {"response_type": "answer", "segments": segments, "message": ""}
    )


def make_stub_app() -> web.Application:
    app = web.Application()

    async def handle_embed(request: web.Request) -> web.Response:
        body = await request.json()
        embeddings = [fake_embed(t) for t in body["input"]]
        return web.json_response({"embeddings": embeddings})

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        # If the client asked for constrained JSON (`format`), the segmented
        # method is in use — emit a JSON object; otherwise emit markdown.
        if body.get("format"):
            answer = build_stub_segmented(body["messages"])
        else:
            answer = build_stub_answer(body["messages"])

        response = web.StreamResponse(
            status=200, headers={"Content-Type": "application/x-ndjson"}
        )
        await response.prepare(request)

        words = answer.split(" ")
        chunk_size = max(1, len(words) // 5)
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                piece += " "
            payload = {"message": {"role": "assistant", "content": piece}, "done": False}
            await response.write((json.dumps(payload) + "\n").encode())
        await response.write(
            (json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode()
        )
        await response.write_eof()
        return response

    app.router.add_post("/api/embed", handle_embed)
    app.router.add_post("/api/chat", handle_chat)
    return app


async def start_stub_server() -> TestServer:
    server = TestServer(make_stub_app())
    await server.start_server()
    return server
