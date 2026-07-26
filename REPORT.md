# REPORT — Inline-Quotes RAG: v1 → v2 → v3 evaluation & comparison

This report is the **evaluation and change history** of the system across three
iterations. It exists so a developer can see *what was tried, what was measured,
what won, and why* before changing anything — and avoid re-running experiments
that were already done (and sometimes already refuted).

It is organised by **component**, and within each component **chronologically
(v1 → v2 → v3)**. The **citation generation** piece is the deepest section
because it is the product; retrieval, models, evaluation, and the supporting
components follow.

The companion [DECISIONS.md](DECISIONS.md) explains the *reasoning and
trade-offs* behind each choice; this file carries the *numbers and findings*.
The architecture diagram lives in [README.md](README.md#architecture).

---

## 0. TL;DR — current (v3) defaults and the one-line reason for each

| Setting | v3 default | One-line reason |
|---|---|---|
| `ollama.chat_model` | `gemma4:latest` | Wins every quality axis; 100% verbatim, 82% citation correctness, 0 hallucinations (§3, §4) |
| `ollama.embed_model` | `nomic-embed-text` | Best F1/recall on the exact-id golden set; `bge-m3` (v2's pick) is actually weakest (§3) |
| `rag.mode` | `dense` | Best F1 at the shipped `k=5`; hybrid only wins at `k=3` with BM25 down-weighted (§3) |
| `rag.top_k` | `5` | Correctness is recall-capped; recall 0.81 @k5 vs 0.65 @k3 (§3) |
| `generation.streaming_method` | `segmented` | Lowest TTFT and best quality; `citation_first` only wins total-time (§2) |
| `generation.citation_style` | `inline` | The PROBLEM_STATEMENT format — evidence under each claim (§2) |

**Cross-version comparability warning (read before comparing numbers):**
v1 had *no* citations or eval. v2 and v3 used **different evaluation suites and
different retrieval ground truth** — v2 scored relevance with *keyword
weak-labels* over `cases.yaml`; v3 scores against *exact `feedback_record_id`s*
in `golden_set.yaml`. Therefore **v2 and v3 retrieval numbers are NOT on the same
scale** and must not be compared directly. What *is* comparable across v2/v3 is
the *direction of the conclusions* and the generation-quality metric definitions
(behaviour, verbatim, injection, hallucinations), though even those run on
different case sets. Every table below is labelled with its version and suite.

---

## 1. Version overview

| | v1 (baseline) | v2 | v3 (current) |
|---|---|---|---|
| Citations | none (plain summary) | inline quotes introduced | refined + new method + styles |
| Citation methods | — | `segmented`, `markdown` | + `citation_first` |
| Citation rendering | — | references section (`↳ S1`) | + `inline` (`[id]` + blockquote), **new default** |
| Backend | OpenAI (removed) | Ollama / HuggingFace | same |
| Retrieval | dense only | + hybrid (BM25+RRF), + optional rerank | same code, re-evaluated |
| Embedders evaluated | — | nomic, mxbai, bge-m3 | same 3, exact-id re-eval |
| Chat models evaluated | — | gemma3n:e4b, gemma3:4b, qwen3:8b | gemma4:latest, gemma3n:e4b |
| Multi-turn / server | no | yes (sessions + FastAPI SSE) | same |
| Eval ground truth | — | keyword weak-labels | **exact ids (golden set)** |
| Retrieval metrics | — | P/R/MRR/nDCG | + **F1**; MRR demoted to diagnostic |
| Citation metrics | — | grounding, verbatim | + **faithfulness, correctness, all-golden** |
| Logging | — | per-session (chat only) | + one-shot path fixed, `retrieved_feedback_ids` |

---

## 2. Citation generation (the core)

### 2.1 The problem and its evolution

**v1** produced a plain paraphrased summary with *no link back to source
feedback* — untrustworthy by construction. **v2** introduced inline quotes:
verbatim excerpts cited by `feedback_record_id`, validated (an id must be in the
retrieved set; a quote must be an exact substring of its record). **v3** kept the
validation guarantee and refined *how the model emits citations* (a new method)
and *how they are rendered* (a new default style).

Two orthogonal axes were explored — **how the model emits** citations
(`streaming_method`) and **how we render** them (`citation_style`).

### 2.2 Emission methods — every method tested

| Method | Introduced | What the model emits | Status |
|---|---|---|---|
| `markdown` | v2 | Free prose with `[id]` markers + `> "quote" — id` blockquotes | Kept, non-default |
| `segmented` | v2 | One JSON object; per-segment `{text, citations:[{id,quote}]}` | **DEFAULT** |
| "reverse-order" (idea) | v2 | ids first, then prose — *theorised only* | Superseded by `citation_first` |
| `citation_first` | v3 | Same JSON, per-segment `{citations, text}` (ids before prose) | Kept, non-default |

The v2 "reverse-order" idea (emit ids first so they validate while prose streams)
was rejected in v2 *on theory*. **v3 actually built and measured it** as
`citation_first` — the honest thing to do rather than assert. See §2.4.

### 2.3 v2 head-to-head: `segmented` vs `markdown`

Measured in v2 across 3 models (suite: `cases.yaml`, retrieval bge-m3/dense/k=3):

| model | method | behaviour | cite-policy | verbatim | grounding | injection | halluc |
|---|---|---|---|---|---|---|---|
| gemma3n:e4b | segmented | 91% | 86% | 88% | 100% | 100% | 0 |
| gemma3n:e4b | markdown | 77% | 68% | 100% | 98% | 91% | 1 |
| gemma3:4b | segmented | 91% | 86% | 70% | 96% | 96% | 3 |
| gemma3:4b | markdown | 77% | 73% | 100% | 92% | 91% | 5 |
| qwen3:8b | segmented | 91% | 91% | 100% | 100% | 91% | 0 |
| qwen3:8b | markdown | 77% | 77% | 100% | 100% | 91% | 0 |

**Finding (consistent across all 3 models):** `markdown` reaches 100% verbatim
(it quotes fewer, "safe" snippets in free prose) but is markedly worse at the
*behavioural contract* — 77% vs 91% behaviour, lower citation-policy, and more
hallucinated citations (up to 5). `segmented`'s typed `response_type` makes
answer/refuse/clarify a field rather than something to infer from prose, and its
grounding is 96–100% with 0–3 hallucinations. → **`segmented` chosen as the v2
default** for trustworthiness; `markdown` retained for raw quote fidelity / lowest
TTFT.

### 2.4 v3 head-to-head: `segmented` vs `citation_first` (the requested experiment)

Measured in v3 on **both** default-candidate models (suite: `golden_set.yaml`,
retrieval nomic/dense/k=5 — identical across rows, so all deltas are the method):

| model | method | TTFT | total | tok/s | behaviour | cite-policy | verbatim | faithfulness | correctness | all-golden |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma3n:e4b | segmented | **12.9 s** | 33.4 s | 3.30 | 93% | 90% | 89% | 100% | 71% | 58% |
| gemma3n:e4b | citation_first | 21.9 s | **26.2 s** | 2.77 | 90% | 87% | 85% | 100% | 71% | 58% |
| gemma4:latest | segmented | **15.7 s** | 59.7 s | 2.00 | 97% | 97% | 100% | 100% | **82%** | **74%** |
| gemma4:latest | citation_first | 33.3 s | **50.7 s** | 2.10 | 97% | 97% | 100% | 100% | 76% | 68% |

**Finding — the trade-off is consistent and splits both ways:**

| | gemma3n:e4b | gemma4:latest |
|---|---|---|
| Total time (citation_first vs segmented) | **−22%** (33.4→26.2) | **−15%** (59.7→50.7) |
| TTFT (citation_first vs segmented) | **+70%** (12.9→21.9) | **+112%** (15.7→33.3) |
| Citation correctness | 71% = 71% | 82% → **76%** (worse) |

- **Total response time genuinely improves** under `citation_first` (−15 to
  −22%): committing to the sources first yields tighter, more targeted claims, so
  fewer tokens are generated for the same content.
- **TTFT gets substantially worse** (+70 to +112%), and the penalty *grows with
  model size*. This is structural: before a single word of prose exists the model
  must emit `{"citations":[{"id":"<36-char uuid>","quote":"…"}],"text":"` — tens
  of scaffolding tokens. The hoped-for "validate concurrently" saving cannot
  materialise: validation is a set-membership + substring test costing
  **microseconds**; the LLM is the only bottleneck.
- **Quality never improved** and on gemma4 got worse (correctness 82%→76%,
  all-golden 74%→68%) — committing to ids before reasoning through the claim
  makes the model settle for fewer sources.

**Decision: `segmented` remains the default.** In a *streaming* UI, TTFT is the
felt latency and is paid every turn; a 9–18 s longer wait for the first word is
worse than finishing a few seconds later. `citation_first` is retained because
its trade-off inverts for **batch / non-streaming** work (only total time
matters there), and it has one structural advantage the default cannot have:
because ids arrive before the prose, a claim whose citations are *all*
hallucinated is **suppressed entirely** (never shown, then stripped). This is
implemented and unit-tested.

### 2.5 The TTFT engineering result that makes JSON streaming viable at all

Both JSON methods depend on one implementation detail (introduced v2, retained
v3). The naïve way to stream a JSON answer — wait for each `segments[i]` object
to close, then render — gave `gemma3n:e4b` a **63 s TTFT** (3 chunks for a whole
answer): nothing shows until an entire claim + citations + quote exist.
`SegmentStreamParser` instead parses the growing JSON incrementally and emits the
current segment's `text` field **character-by-character as generated** (resolving
JSON escapes on the fly), attaching validated citations when the object closes.
Same model, same answer: **63 s → ~4 s warm** (3 chunks → 128). Every TTFT number
in this report rests on that; without it, constrained JSON is unusable for
streaming.

### 2.6 Rendering styles — `references` (v2) vs `inline` (v3 default)

Because segments carry structured `{id, quote}`, rendering is fully deterministic
(never dependent on the model formatting markdown correctly) and switchable by
config:

- **`references` (v2, now optional):** per-claim handle line `↳ S1✓ · S2` (`✓` =
  verbatim-verified) + one trailing **References** section mapping each handle →
  `feedback_record_id` + source + quote. Best when an answer cites the same few
  records repeatedly.
- **`inline` (v3, NEW DEFAULT):** the PROBLEM_STATEMENT format — `[id]` markers in
  the claim, verbatim blockquote directly beneath it, no trailing section.
  Evidence sits next to the claim it supports.

v3 changed the default to `inline` because it is the format the assignment
specifies and it reads better for single answers. `references` is one config line
away. Live-verified output (gemma4, default config):

```
One user reported that for months the app has been super slow and freezes,
even after reinstalling it. [e057891b-…]
> "for months the app has been super slow and freezes. I uninstalled and
   reinstalled, and it doesn't get fixed." — e057891b-…
```

### 2.7 What the v3 citation metrics revealed (new in v3)

v2 measured grounding + verbatim. v3 added **faithfulness** (cited ids ⊆
retrieved context) and **correctness** (golden ids present in the answer, plus a
strict all-golden-cited rate). These expose an end-to-end picture v2 could not:

| stage | gemma3n:e4b | gemma4:latest | meaning |
|---|---|---|---|
| recall@5 (retrieval) | 81.6% | 81.6% | ceiling — golden records placed in context |
| correctness (answer) | 70.6% | **81.8%** | golden records that reached the user |
| all-golden-cited | 57.9% | **73.7%** | queries where *every* golden record was cited |
| faithfulness | 100% | 100% | citations invented outside context: **none** |

The decisive number: **gemma4's 81.8% correctness ≈ the 81.6% recall ceiling** —
it cites essentially every golden record it is handed, so the remaining loss is
*retrieval's*, not the model's. Both models invent nothing (**0 hallucinated
citations across all four configs**), so the failure mode is *omission*, never
*fabrication* — the right way round for a trust tool. The two levers are distinct:
`top_k` for the retrieval loss (§3), prompt/model capability for the generation
loss.

---

## 3. Retrieval (embedder, mode, top_k)

### 3.1 Evolution

- **v1:** dense-only (ChromaDB) over summary embeddings.
- **v2:** added lexical **BM25**, **RRF** fusion (`hybrid`), and an optional
  cross-encoder **reranker** (`hybrid_rerank`). Swept 3 embedders × {dense,hybrid}
  × top_k × RRF weight, scored with **keyword weak-labels**.
- **v3:** same retrieval code, re-evaluated against the **exact-id golden set**.

### 3.2 v2 conclusions (keyword labels — since overturned)

v2's sweep concluded: **`bge-m3` best** (nDCG@3 ≈ 0.79, MRR 0.94), and **dense
beats hybrid everywhere**. Default shipped: `bge-m3 / dense / k=3`.

### 3.3 v3 conclusions (exact ids — top configs by F1)

| Embedder | Mode | k | sw | P@k | Recall@k | **F1@k** | nDCG@k | MRR |
|---|---|---|---|---|---|---|---|---|
| nomic-embed-text | hybrid | 3 | 0.3 | 0.561 | 0.653 | **0.555** | 0.767 | 0.842 |
| nomic-embed-text | dense | 3 | — | 0.544 | 0.661 | 0.543 | 0.752 | 0.842 |
| mxbai-embed-large | hybrid | 3 | 1.0 | 0.561 | 0.630 | 0.543 | 0.742 | 0.816 |
| **nomic-embed-text** ★ | **dense** | **5** | — | 0.442 | **0.805** | 0.527 | 0.772 | 0.842 |
| bge-m3 | dense | 3 | — | 0.456 | 0.544 | 0.451 | 0.640 | 0.807 |

**Two v2 conclusions overturned by real ground truth:**

1. **`nomic-embed-text` > `bge-m3`.** v2's keyword labels ranked `bge-m3` first;
   against exact ids it is the *weakest* of the three (F1 0.451 vs nomic 0.543 at
   k=3). The keyword proxy rewarded lexical overlap that did not correspond to
   answering the query.
2. **Hybrid is not uniformly worse.** It wins at k=3 once BM25 is down-weighted
   (`sparse_weight=0.3`, F1 0.555 vs dense 0.543); equal-weight hybrid is worse
   (0.524). The mode preference also flips with k — dense wins at k=5. There is no
   single "hybrid vs dense" answer; it interacts with k and BM25 weight.

### 3.4 Why the shipped default is `nomic/dense/k=5`, not the F1 winner

| | F1 | Recall@k | Correctness ceiling |
|---|---|---|---|
| hybrid / k=3 / sw=0.3 (F1 winner) | 0.555 | 0.653 | 65% |
| **dense / k=5 (shipped)** | 0.527 | **0.805** | **81%** |

F1 differs by 0.028 — **noise at 19 scored turns** — while recall differs by
0.15. Because **end-to-end citation correctness is capped by recall@k**, k=3
leaves ~35% of golden sources uncitable no matter how good generation is. k=8 was
rejected: recall rises to 0.86 but precision collapses to 0.30 (the model must
sift 8 records for ~2.4 useful ones). `dense/k=5` is the recall/precision balance
for a *complete, sourced* answer.

### 3.5 Reranker — implemented, never benchmarked (all 3 versions)

`hybrid_rerank` (cross-encoder, `sentence-transformers`) is implemented,
config-gated, and unit-tested with a faked encoder, but **has never been measured
in this environment**.

---

## 4. Generation model

### 4.1 Evolution

- **v1:** OpenAI (removed) → `gemma3:4b` placeholder default.
- **v2:** evaluated `gemma3n:e4b`, `gemma3:4b`, `qwen3:8b`. Default `gemma3n:e4b`
  — the only model with 100% injection resistance + 0 hallucinations; `qwen3:8b`
  scored higher on quality but leaked an injection canary; `gemma3:4b` fastest but
  weakest (70% verbatim, 3–5 hallucinations).
- **v3:** evaluated `gemma4:latest` (9.6 GB — it *does* exist in the registry)
  vs `gemma3n:e4b`. **`gemma4:latest` is the new default.**

### 4.2 v3 model comparison (segmented, golden set)

| model | behaviour | cite-policy | verbatim | correctness | all-golden | halluc | TTFT | total |
|---|---|---|---|---|---|---|---|---|
| **gemma4:latest** ★ | **97%** | **97%** | **100%** | **82%** | **74%** | 0 | 15.7 s | 59.7 s |
| gemma3n:e4b | 93% | 90% | 89% | 71% | 58% | 0 | 12.9 s | 33.4 s |

**Finding:** `gemma4:latest` wins every quality axis, most importantly cites
essentially all retrievable golden records (correctness ≈ recall ceiling). Cost
is ~1.8× total latency on this 4 GB-VRAM laptop (85% CPU-offloaded — hardware,
not inherent). The gap also shows qualitatively: on the same inputs `gemma3n`
**echoes raw feedback** as its claims ("Ca Canva is sooo slow very slow…"),
whereas `gemma4` writes a real analyst claim and evidences it. → **default
`gemma4:latest`; `gemma3n:e4b` is the latency-optimised alternative** (one config
line), still with zero hallucinations.

---

## 5. Evaluation methodology evolution

| | v2 | v3 |
|---|---|---|
| Ground truth | keyword weak-labels (a record is relevant if its text contains any keyword) | exact `feedback_record_id`s per query (1–5), taxonomy-derived, id-validated by test |
| Suite | `cases.yaml` (~20 cases) | `golden_set.yaml` (24 cases / 26 turns; 19 retrieval-scored) |
| Retrieval metrics | P/R/MRR/nDCG | + **F1** (primary); **MRR demoted to diagnostic** |
| Citation metrics | grounding, verbatim | + **faithfulness**, **correctness**, **all-golden-cited** |

**Why the ground-truth change mattered:** v2's "ground truth" was effectively a
regex — it rewarded lexical overlap, not whether a record answers the question.
Replacing it with exact ids **flipped the embedder ranking and the dense/hybrid
verdict** (§3.3). This is the single most important methodological lesson of v3:
**retrieval conclusions are only as good as the relevance labels.**

**Why MRR was demoted:** the LLM consumes top-k as an **unordered context block**,
so *which* records are present bounds answer quality, not their order. Set metrics
(P/R/F1) are primary; nDCG@k is a secondary signal for choosing k (it rewards
early hits); MRR only inspects the first relevant hit and **saturates at
0.81–0.87 across every config**, so it cannot discriminate — it is reported, not
used to select defaults.

---

## 6. Supporting components (introduced v2, refined v3)

- **Multi-turn sessions** (`src/session.py`): per-`(user, session)` memory,
  rolling window + running summary for long chats, per-session `asyncio.Lock` for
  safe concurrency, TTL eviction. Unchanged v2→v3.
- **FastAPI SSE server** (`server.py`): concurrent multi-user `/chat`. v3 added a
  byte-fidelity guarantee — SSE preserves leading spaces, newlines and em-dashes
  exactly (citations depend on it), now pinned by a test.
- **`config.yaml`** single source of truth: v3 added `citation_style` and the
  `citation_first` method to `streaming_method`.
- **Prompts** externalised to `prompts/*.txt`: v3 added `system_citation_first.txt`.
- **Logging** (`src/logging_utils.py`): v2 logged chat only; **v3 fixed the
  one-shot `query()` path (it emitted nothing) and added a first-class
  `retrieved_feedback_ids` field** to every query/answer event, verified across
  query/chat/serve.
- **Stale-index guard** (v3): changing the embedder without re-indexing now raises
  an actionable "re-index with …" message instead of a cryptic ChromaDB
  dimension error.

---

## 7. Defaults — how they changed and why

| Setting | v1 | v2 | v3 | Why v3 differs |
|---|---|---|---|---|
| embed_model | nomic | **bge-m3** | **nomic-embed-text** | exact-id eval overturned the keyword-label pick |
| rag.mode | dense | dense | dense | still best at k=5 (hybrid only wins at k=3) |
| rag.top_k | 5 | **3** | **5** | correctness is recall-capped; k=3 caps recall at 0.65 |
| chat_model | gemma3:4b | **gemma3n:e4b** | **gemma4:latest** | gemma4 wins every quality axis |
| streaming_method | — | segmented | segmented | citation_first measured, loses on TTFT |
| citation_style | — | references | **inline** | PROBLEM_STATEMENT format; evidence under each claim |

### When to change a default (developer guidance)

- **More complete multi-source answers** → raise `top_k` (correctness is
  recall-capped; recall@8 = 0.86 vs 0.81 @5, at a precision cost).
- **Batch / non-streaming workload** → `streaming_method: citation_first` (−15–22%
  total time; TTFT penalty irrelevant when nobody watches tokens; re-check
  correctness for your model — neutral on gemma3n, −6 pts on gemma4).
- **Latency-constrained / weak hardware** → `chat_model: gemma3n:e4b` (~1.8× faster,
  still 0 hallucinations, ~11 pts lower correctness).
- **Answers that cite the same few records repeatedly** →
  `citation_style: references`.
- **Corpus with rare exact terms** (SKUs, error codes) → `mode: hybrid` +
  `sparse_weight: 0.3` (BM25's edge is absent in this short-review corpus but real
  elsewhere).

---

## 8. Caveats

- **Latencies are hardware-bound.** A 4 GB-VRAM laptop cannot hold a 7.5–9.6 GB
  chat model and the embedder at once, so Ollama swaps them per stage. *Relative*
  comparisons hold — every config pays the same tax.
- **The golden set is small and single-author** (26 turns, 19 retrieval-scored).
  Exact ids beat v2's keyword labels, but they were curated by one author from the
  taxonomy, not multi-annotator-adjudicated. **Differences under ~0.03 F1 are
  noise** — the reason §3.4 does not select on F1 alone.
- **Reranker unmeasured** (§3.5) — implemented and unit-tested, blocked by Ollama's lack of a rerank endpoint.
- **Cross-version numbers are directional, not apples-to-apples** — different
  suites and (for retrieval) different relevance definitions. Compare conclusions
  and within-version tables, not raw figures across v2↔v3.

---

## 9. Reproduction

```bash
uv sync --group dev
ollama serve && ollama pull gemma4:latest && ollama pull nomic-embed-text
uv run python main.py index --data-dir data --index-path .chroma_db

uv run python -m eval.build_taxonomy               # themes behind the golden set
uv run python -m eval.sweep --phase retrieval      # -> eval/results/retrieval_sweep.json
uv run python -m eval.sweep --phase generation \
    --models "gemma4:latest,gemma3n:e4b" --methods "segmented,citation_first"
uv run python -m eval.run_eval --mode dense --method segmented --style inline
```

Raw results: `eval/results/{retrieval_sweep,generation_sweep,best_retrieval}.json`.
Offline correctness of the whole pipeline (all 3 methods, both styles, all modes)
is covered by `uv run pytest` (271 tests).
