# DECISIONS.md — design rationale & decision log (v1 → v2 → v3)

This is the **decision log**: for each design choice, *what options were
considered, what was decided, why, and when to revisit it*. It is written so a
developer can understand the reasoning before changing anything and **not
re-litigate settled experiments** (see §"Do not re-try" at the end).

It pairs with [REPORT.md](REPORT.md), which holds the **numbers**; this file
holds the **why**. Ordered by importance: **citations first**, then retrieval,
models, evaluation, and supporting components.

Everything runs on open-weight models via **Ollama** (preferred) or
**HuggingFace** (fallback). No OpenAI dependency anywhere.

---

## D1. How the model emits citations (`streaming_method`) — THE core decision

**Requirement:** stream an answer, weave in verbatim quotes cited by
`feedback_record_id`, and validate them — without wrecking time-to-first-token.

**Options considered across versions:**

| Method | Where | Verdict | Reasoning |
|---|---|---|---|
| Plain summary, no citations | v1 | Replaced | Untrustworthy — no link to source |
| `markdown` (free prose + `[id]` + blockquotes) | v2 | Kept, non-default | Natural prose & lowest TTFT, but formatting is model-dependent/fragile and behaviour/hallucination metrics are worse (REPORT §2.3) |
| `segmented` (constrained JSON `{text, citations}`) | v2 | **DEFAULT** | Typed `response_type` + structured citations → best behaviour, grounding, injection resistance; validation is trivial off the structure |
| "reverse-order" ids-first | v2 (idea) | Built in v3 as `citation_first` | Don't re-argue on theory — it was measured |
| `citation_first` (JSON `{citations, text}`) | v3 | Kept, non-default | Cuts *total* time 15–22% but **worsens TTFT 70–112%** and never improves quality (REPORT §2.4) |

**Why `segmented` is the default (and the reasoning that should survive future
changes):**

1. **Trust is the product.** The feature's whole value is that a claim is backed
   by a real, verbatim, correctly-attributed quote. `segmented` gives the model a
   typed contract (`response_type` ∈ answer/no_answer/clarify, plus
   `{id, quote}` per claim), so refusing a trap query or declining to cite is a
   *field*, not something to infer from prose. Across all models this yields the
   best behaviour (91–97%), 96–100% grounding, and the fewest hallucinated
   citations. `markdown` at 77% behaviour and up to 5 hallucinations is the
   cautionary counter-example.
2. **TTFT is what a streaming UI optimises.** `citation_first` was the one idea
   that *sounded* like it should help latency (validate ids while prose streams).
   It doesn't: validation costs microseconds, and forcing the model to emit ~20
   tokens of `{"citations":[{"id":"<uuid>"…` before any prose makes TTFT *worse*,
   more so on bigger models (+112% on gemma4). Its total-time win only matters
   when nobody is watching tokens arrive.

**When to revisit:** choose `citation_first` for **batch / offline** generation
(total time is the metric there) — but re-check citation correctness for your
model (it was neutral on gemma3n, −6 pts on gemma4). Choose `markdown` only if
you need absolutely maximal quote fidelity and accept weaker refuse/clarify
behaviour.

**One structural property worth preserving:** `citation_first` uniquely lets us
**suppress a fully-hallucinated claim before any prose is shown** (ids arrive
first). `segmented` can only drop the reference line after the fact. If a future
requirement is "never show an ungrounded sentence at all," that is the reason to
prefer `citation_first` despite its TTFT cost.

---

## D2. How citations are rendered (`citation_style`)

**Options:** `references` (v2) vs `inline` (v3, new default).

- **`inline` (v3 default)** — `[feedback_record_id]` markers in the claim, with
  the verbatim `> "quote" — id` blockquote directly beneath it. This is the
  format the assignment's PROBLEM_STATEMENT specifies; evidence sits next to the
  claim, which reads best for a single answer.
- **`references`** — compact per-claim handles (`↳ S1✓`) + one trailing
  **References** section. Better when an answer cites the same handful of records
  many times and inline 36-char UUIDs would be noise.

**Why this is config, not code:** because `segmented`/`citation_first` produce
structured `{id, quote}`, both styles are rendered deterministically by
`CitationFormatter` — the model never has to format markdown correctly. Switching
is one line. Do **not** re-introduce model-side formatting of the references
section; that regresses to `markdown`'s fragility.

---

## D3. Validation is inline, non-blocking, and strict (v2, unchanged)

- **Inline & non-blocking:** the citable id set is fixed by retrieval *before*
  generation, so validating a citation is a set-membership test (`id ∈ retrieved`)
  plus a whitespace/case-tolerant substring test (`quote ⊂ record`). It never
  buffers the full answer and never stalls the stream.
- **Strict on quotes by design:** near-verbatim quotes (a dropped comma) score as
  *unverified* rather than being fuzzy-matched. This keeps the bar comparable
  across model swaps. If you loosen this, every historical verbatim number moves.
- **Hallucinated ids are dropped from the render** but retained in the *raw*
  citations used for eval — so metrics measure the model, not the safety net
  (this is why "faithfulness" can be <100% in principle even though the user
  never sees a bad id).

---

## D4. Retrieval: embedder, mode, top_k — and the ground-truth lesson

**Evolution:** v1 dense-only → v2 added BM25 + RRF (`hybrid`) + optional rerank →
v3 re-evaluated the same code against exact-id ground truth.

**The most important lesson in the whole project:** v2 chose `bge-m3 / dense /
k=3` based on **keyword weak-labels**. v3's exact-id golden set **overturned
both halves** of that — `nomic-embed-text` is actually best and `bge-m3` worst,
and `hybrid` can beat `dense` at k=3. The v2 conclusions weren't wrong reasoning;
they were built on a relevance proxy (keyword overlap) that didn't correspond to
answering the question. **Retrieval conclusions are only as trustworthy as the
relevance labels** — treat any future retrieval change as gated on the golden set,
not intuition.

**Current decision (`nomic / dense / k=5`) and why it is NOT the F1 winner:** the
F1-optimal config is `nomic/hybrid/k=3/sw=0.3` (F1 0.555). It ships `dense/k=5`
(F1 0.527) anyway because:

- F1 differs by 0.028 — **noise at 19 scored turns**.
- **End-to-end citation correctness is capped by recall@k**, and k=5 gives recall
  0.81 vs k=3's 0.65. The k=3 config makes ~35% of golden records uncitable no
  matter how good generation is. For a *complete, sourced* answer, recall is the
  binding constraint, so the default optimises recall subject to acceptable
  precision. (k=8 rejected: precision collapses to 0.30.)

**Why the LLM sees top-k as a set (drives metric choice):** the retrieved records
are handed to the model as one unordered context block, so *which* records are
present matters more than their order. That is why set metrics (P/R/F1) select
the default, nDCG is only a tiebreak for k, and MRR is a diagnostic (it saturates
at ~0.84 and can't discriminate).

**Reranker:** implemented + unit-tested, **never benchmarked**. **Ollama has no native rerank endpoint** — it exposes
only the embedding layer, not a cross-encoder's classification head, so there is
no local substitute. Do not spend time trying to `ollama pull` a reranker; it
won't score pairs through the API. Re-enable with `uv sync --extra rerank` where
HF downloads work.

---

## D5. Generation model

**Evolution:** v1 `gemma3:4b` placeholder → v2 default `gemma3n:e4b` → v3 default
`gemma4:latest`.

- **v2 reasoning:** `gemma3n:e4b` was chosen over the higher-scoring `qwen3:8b`
  because qwen3 leaked an injection canary — a *safety* regression outweighs a
  verbatim gain for a trust tool. `gemma3:4b` was the speed floor (weakest quality,
  most hallucinations).
- **v3 reasoning:** `gemma4:latest` (9.6 GB — it genuinely exists in the registry;
  don't assume only gemma3/gemma3n do) wins **every** quality axis: 97% behaviour,
  97% citation-policy, 100% verbatim, 82% correctness, 0 hallucinations. Crucially
  its correctness (82%) ≈ the retrieval recall ceiling (81.6%), i.e. it cites
  essentially everything it is given. It costs ~1.8× total latency here (85%
  CPU-offloaded on 4 GB VRAM — hardware, not inherent).

**Qualitative tell that decided it:** on identical inputs, `gemma3n` **echoes raw
feedback** as "claims" ("Ca Canva is sooo slow very slow…") while `gemma4` writes
an analyst claim and *evidences* it. Both pass verbatim checks, but only the
latter is the feature the assignment asks for.

**When to revisit:** ship `gemma3n:e4b` on latency-constrained or weak hardware
(~1.8× faster, still 0 hallucinations, ~11 pts lower correctness). Re-run the
generation sweep whenever the corpus, prompts, or a candidate model changes —
it's one `eval.sweep --phase generation` command.

---

## D6. Evaluation: ground truth and metric selection

- **v2 → v3 ground truth:** keyword weak-labels → **exact `feedback_record_id`s**
  curated from `eval/build_taxonomy.py` output into `eval/golden_set.yaml`
  (1–5 relevant ids per answerable query; trap/adversarial/clarify carry none).
  A test asserts every golden id exists in the corpus, so a typo can't silently
  depress scores.
- **Metric selection reasoning:** set metrics (P/R/F1) are primary (unordered
  context); nDCG@k secondary (picks k); **MRR demoted to diagnostic** (saturates).
  Citation metrics added in v3: **faithfulness** (no invented ids) and
  **correctness** (golden ids reached the answer, end-to-end — a retrieval miss
  counts against the answer on purpose).
- **Staged sweep:** retrieval sweep (no LLM, fast) picks the retrieval config;
  generation sweep runs only on the winner. Keeps the search tractable on a laptop
  and cleanly separates "did we retrieve the right records" from "did the model
  cite them."

---

## D7. Multi-turn, concurrency, sessions (v2, unchanged in v3)

- `SessionManager` keyed by `(user_id, session_id)`; per-session `asyncio.Lock`
  so different users run in parallel while same-session turns serialise (shared
  history).
- **Bounded long chats:** rolling window of recent turns verbatim + a running
  summary of older turns (summarise once it overflows), capped by
  `max_history_tokens`. Cheaper than re-summarising every turn, and history never
  grows unbounded.
- Follow-ups are contextualised into a standalone retrieval query (`prepend`
  default — cheap; `rewrite` uses an extra LLM call for higher recall).
- In-memory store behind a small seam so Redis could drop in for multi-worker
  deployments (real GPU throughput is still bounded by the single Ollama daemon —
  the concurrency is genuine at the app layer, documented, not hidden).

---

## D8. Backend: why Ollama is preferred (v2, unchanged)

- Keeps weights/quantization/device-dispatch out of the Python process (no
  torch/CUDA matrix); default install stays light.
- Native incremental NDJSON streaming maps onto our `AsyncGenerator[str, None]`
  contract (the HF path needs a background thread + `TextIteratorStreamer`).
- Native **constrained decoding** via the `format` JSON-schema param — the
  `segmented`/`citation_first` methods depend on it.

HuggingFace stays a first-class fallback behind the same provider interfaces.
Note: in *this* environment HF can't download models at all, so only the Ollama
path is exercised end-to-end.

---

## D9. Config & prompts (v2, extended v3)

- **`config.yaml`** is the single source of truth (backend, models, generation,
  retrieval, session, logging, server). Precedence:
  `dataclass defaults < config.yaml < env vars < CLI flags`. Secrets (`HF_TOKEN`)
  are env-only. v3 added `generation.citation_style` and extended
  `streaming_method` with `citation_first`.
- **Prompts** live in `prompts/*.txt`, loaded by `src/prompts.py` — diffable and
  editable without touching Python. v3 added `system_citation_first.txt`
  (identical contract to `system_segmented.txt` but with the `{citations, text}`
  key order).

---

## D10. Logging (v2, fixed v3)

Per-`(user, session)` JSONL under `logs/`, with timed spans per stage and citation
validation counts. **v2 bug fixed in v3:** the one-shot `query()` path created no
logger at all — only `chat()` was instrumented. v3 instruments both and adds a
first-class **`retrieved_feedback_ids`** field to every query/answer event (empty
when retrieval didn't run), so any turn is fully reconstructable. Verified across
`query`, `chat`, and `serve`.

---

## Do NOT re-try (already settled — reasons above)

- **"Emit citation ids first to lower latency."** Built and measured as
  `citation_first`; it lowers *total* time but *raises* TTFT and doesn't improve
  quality. Only use it for batch. (D1)
- **"`bge-m3` is the best embedder."** True only under v2's keyword labels; false
  against exact ids, where it is the weakest. (D4)
- **"Dense always beats hybrid here."** A v2 keyword-label artefact; hybrid wins
  at k=3 with `sparse_weight=0.3`. (D4)
- **"Pick the retrieval default on F1 / nDCG / MRR."** F1 ties within noise; MRR
  saturates; the binding constraint is recall (correctness is recall-capped). (D4)
- **"`ollama pull` a reranker model."** Ollama has no rerank endpoint; it can't
  score (query, doc) pairs. Use the `sentence-transformers` cross-encoder where HF
  downloads work. (D4)
- **"Let the model format the references section as markdown."** That is the
  `markdown` method's fragility; structured rendering exists to avoid it. (D2)

## Known limitations

- **Reranker unmeasured** (env: no HF downloads + no Ollama rerank endpoint).
- **Golden set small & single-author** (26 turns, 19 scored) — exact ids, but not
  multi-annotator; differences under ~0.03 F1 are noise.
- **Latencies hardware-bound** (4 GB VRAM ⇒ model/embedder swapping); relative
  comparisons hold, absolute numbers won't transfer.
- **Strict verbatim matching** — punctuation drift scores as unverified by design.
- **In-memory sessions** — not shared across processes; needs the Redis seam for
  multi-worker deployments.
