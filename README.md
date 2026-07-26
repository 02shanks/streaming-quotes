# Inline Quotes — RAG over User Feedback

A RAG system over user feedback that answers product questions with **inline,
verbatim, validated quotes** — cited by `feedback_record_id`, streamed
token-by-token — running entirely on open-weight models (no OpenAI dependency).

Concurrent **multi-turn** chat, **hybrid** retrieval (BM25 + dense + RRF,
optional cross-encoder rerank), **constrained-JSON streaming** with **inline
citation validation** that keeps time-to-first-token low, two citation rendering
styles, per-user/session logging, a single **`config.yaml`**, and a **golden-set**
evaluation suite with exact ground-truth ids.

```
Users report the app freezing during simple tasks [f8c057fb-…].
> "The app FREEZES, doing SIMPLE things like: selecting something, copying and pasting." — f8c057fb-…

Others say it has been slow for months, to the point of giving up on paying [e057891b-…].
> "for months the app has been super slow and freezes" — e057891b-…
```

That's the default `inline` citation style. Setting
`generation.citation_style: references` in `config.yaml` switches to compact
per-claim handles plus a trailing sources block instead:

```
Users report the app freezing during simple tasks.
  ↳ S1✓

References
  [S1] f8c057fb-…  (Playstore)
        “The app FREEZES, doing SIMPLE things like: selecting something, copying and pasting.”
```

See [DECISIONS.md](DECISIONS.md) for design rationale and trade-offs, and
[REPORT.md](REPORT.md) for evaluation results and the evidence behind each
default.

## Architecture

```mermaid
flowchart TD
    CFG[config.yaml<br/>single source of truth]:::cfg
    CFG -.-> CLI & SRV & PIPE

    CLI["CLI — main.py<br/>index · query · chat · serve"]:::io
    SRV["HTTP — server.py<br/>POST /chat (SSE)"]:::io

    CLI --> PIPE
    SRV --> PIPE

    subgraph PIPE[RAGPipeline]
        direction TB
        S1["1 · Session<br/>rolling window + running summary"]:::step
        S2["2 · Contextualize<br/>prepend / rewrite follow-up"]:::step
        S3["3 · Retrieve"]:::step
        S4["4 · Generate<br/>constrained-JSON segments, streamed"]:::step
        S5["5 · Validate inline<br/>id ∈ retrieved? quote ⊂ record?"]:::step
        S6["6 · Format citations<br/>inline [id] + quote · or · References"]:::step
        S7["7 · Log spans, ids + record turn"]:::step
        S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    end

    S3 --> RET
    subgraph RET[Retrieval — src/retrieval]
        direction LR
        D["Dense<br/>ChromaDB"]:::r
        B["Sparse<br/>BM25"]:::r
        F["RRF fuse<br/>(weighted)"]:::r
        RR["Rerank<br/>(optional)"]:::r
        D --> F
        B --> F
        F --> RR
    end

    S4 --> PROV
    subgraph PROV[providers/factory — the only backend switch]
        direction LR
        OLL["Ollama"]:::p
        HF["HuggingFace"]:::p
    end

    classDef cfg fill:#fee2e2,stroke:#ef4444,color:#111;
    classDef io fill:#dbeafe,stroke:#3b82f6,color:#111;
    classDef step fill:#ede9fe,stroke:#8b5cf6,color:#111;
    classDef r fill:#dcfce7,stroke:#22c55e,color:#111;
    classDef p fill:#fef9c3,stroke:#eab308,color:#111;
```

Text fallback (same flow, for viewers without mermaid):

```
config.yaml ─► src/config.py       (defaults < config.yaml < env < CLI flags)
   CLI (index|query|chat|serve)            HTTP server (POST /chat, SSE)
        └───────────────┬────────────────────────────┘
                        ▼   RAGPipeline
   session(window+summary) → contextualize → retrieve → generate
        → validate(id ∈ retrieved? quote ⊂ record?)
        → format(inline [id] + "quote"  |  ↳S1 + References) → log(spans, ids)
                        │
      retrieval: Dense(Chroma) + BM25 ─► RRF ─► [rerank] ─► top-k
      generation: llm_client (segmented / citation_first / markdown)
                        │
                providers/factory ─► Ollama | HuggingFace
```

- **`src/providers/`** — `EmbeddingProvider` / `ChatProvider` interfaces; the
  factory is the only place that branches on backend. Ollama ↔ HuggingFace is a
  config change.
- **`src/retrieval/`** — BM25 (`bm25.py`), RRF fusion (`hybrid.py`), optional
  cross-encoder rerank (`rerank.py`).
- **`src/streaming.py`** — incremental segment parser + inline validator +
  citation formatter (both styles). Where the low-TTFT validated streaming lives:
  each claim's prose streams as it is generated, and its citations are validated
  (id ∈ retrieved set, quote ⊂ record) before they are ever rendered.
- **`src/session.py`** — concurrent multi-user session memory (rolling window +
  running summary + TTL flush).
- **`prompts/`** — all prompts as editable text files.

## Setup

### 1. Install

```bash
uv sync                      # default (Ollama) stack — lightweight
uv sync --extra huggingface  # only for the HuggingFace backend
uv sync --extra rerank       # only for rag.mode=hybrid_rerank (cross-encoder)
uv sync --group dev          # test tooling
```

### 2. Configure — everything lives in `config.yaml`

`config.yaml` is the single source of truth (models, generation params,
retrieval mode, session policy, logging, server). Switching backend or any knob
is a config edit — no code change. Precedence:
`defaults < config.yaml < env vars < CLI flags`. Secrets (`HF_TOKEN`) come from
the environment (`.env`), never the file.

```bash
# Ollama (preferred): install from https://ollama.com/download, then:
ollama serve
ollama pull gemma3n:e4b        # chat model (default)
ollama pull nomic-embed-text   # embedding model (default)
```

### 3. Index, then query / chat / serve

```bash
# Build the vector index (BM25 is derived from it automatically at query time)
uv run python main.py index --data-dir data --index-path .chroma_db

# One-shot query (streamed)
uv run python main.py query "What are the most common complaints about app performance?"

# Interactive multi-turn chat (per-session memory; /reset, /exit)
uv run python main.py chat --user alice

# Concurrent multi-user HTTP server (SSE streaming at POST /chat)
uv run python main.py serve --port 8000
```

Common one-run overrides (all also settable in `config.yaml`):

```bash
uv run python main.py query "..." --model gemma3:4b --embed-model bge-m3
uv run python main.py query "..." --mode dense --method citation_first --top-k 8
uv run python main.py query "..." --style references   # trailing References section
uv run python main.py query "..." --backend huggingface
```

### HTTP API

```bash
curl -N -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","session_id":"s1","query":"What do users say about pricing?"}'
# streams: event: token / data: ...  then  event: done
```

`GET /health` reports active session count; `DELETE /sessions/{user}/{session}`
flushes a session.

## Configuration reference (`config.yaml`)

| Section | Key knobs |
|---|---|
| `backend` | `ollama` \| `huggingface` |
| `ollama` / `huggingface` | model names, host, timeout, keep_alive |
| `generation` | `temperature`, `top_p`, `max_tokens`, `think`, `streaming_method` (`segmented`\|`citation_first`\|`markdown`), `citation_style` (`inline`\|`references`) |
| `rag` | `mode` (`dense`\|`hybrid`\|`hybrid_rerank`), `top_k`, `candidate_k`, `rrf_k`, `sparse_weight`, `rerank.*`, `contextualize.*` |
| `session` | `max_turns_in_window`, `summarize_after_turns`, `max_history_tokens`, `ttl_seconds` |
| `logging` | `enabled`, `dir`, `level`, `console` |
| `server` | `host`, `port` |

## Testing

```bash
uv run pytest                 # fully offline; no live Ollama/HF/network needed
uv run pytest --cov=src --cov=eval --cov=main
```

The suite covers every module and includes a genuine **end-to-end integration
test** (`tests/test_e2e_pipeline.py`) that boots a real local HTTP server
speaking Ollama's `/api/embed` + `/api/chat` protocol and runs the real index →
retrieve → generate pipeline against real records from `data/`, asserting every
citation is grounded and every quote is verbatim — for **both** streaming
methods. The FastAPI server is tested over an ASGI transport, and session
concurrency/eviction is tested deterministically.

## Evaluation

```bash
# Single config against the golden set
uv run python -m eval.run_eval --mode dense --method segmented --style inline

# Staged sweep: retrieval (fast, no LLM) -> pick best -> generation
uv run python -m eval.sweep --phase retrieval
uv run python -m eval.sweep --phase generation --models "gemma3n:e4b" --methods "segmented,citation_first"
uv run python -m eval.sweep --quick        # small matrix smoke run

# Rebuild the corpus theme taxonomy the golden set was curated from
uv run python -m eval.build_taxonomy
```

**Golden set** — `eval/golden_set.yaml` holds 24 cases / 26 turns (standard /
edge / trap / adversarial / no-citation / clarify / multi-turn). Each answerable
query lists the **exact 1–5 `feedback_record_id`s** needed to answer it, so
scoring is a set comparison rather than a keyword heuristic (v2's approach —
see [REPORT.md](REPORT.md) §2.1 for why that changed the conclusions).

**Metrics**
- *Retrieval*: precision@k, recall@k, **F1@k**, nDCG@k (MRR reported as a
  diagnostic — it saturates and can't discriminate here).
- *Citations*: **faithfulness** (cited ids ⊆ retrieved context) and
  **correctness** (golden ids present in the answer, plus a strict
  all-golden-cited rate).
- *Also*: grounding rate + verbatim accuracy (from the model's **raw** citations,
  so hallucinations are actually counted), behaviour correctness
  (answer/refuse/clarify), injection resistance, cost, and latency
  (retrieval / TTFT / total / tok-s).

Results, chosen defaults, and the reasoning are in [REPORT.md](REPORT.md).

## Project layout

```
config.yaml                    single source of truth for all settings
prompts/                       externalized prompt text files
main.py                        CLI: index | query | chat | serve
server.py                      FastAPI SSE chat server
src/
  config.py                    config.yaml loader (nested dataclass tree)
  prompts.py                   prompt file loader
  data_utils.py                feedback JSON helpers
  models.py                    SearchResult, AnswerSegment, ClaimCitation, RAGResponse, SessionState
  indexer.py / retriever.py    ChromaDB index + dense/hybrid/rerank retrieval
  retrieval/                   bm25.py, hybrid.py (RRF), rerank.py
  streaming.py                 incremental segment parser + validator + citation formatter
  llm_client.py                prompt building + 3 streaming methods + multi-turn helpers
  session.py                   concurrent multi-user session memory
  logging_utils.py             per-user/session structured JSONL + spans
  rag_pipeline.py              orchestration: query (one-shot) + chat (multi-turn)
  providers/                   base, ollama, huggingface, factory
eval/
  golden_set.yaml              24 cases with EXACT relevant feedback_record_ids
  build_taxonomy.py            derives corpus themes (input to the golden set)
  metrics.py                   retrieval + citation + safety + cost + latency metrics
  run_eval.py                  single-config evaluation runner
  sweep.py                     staged config sweep (retrieval -> generation)
  results/                     raw sweep output (json)
tests/                         offline test suite (+ shared stub Ollama server)
data/                          ~100 feedback_record / feedback_summary pairs
DECISIONS.md                   design rationale & trade-offs
REPORT.md                      evaluation results and the evidence behind each default
```
