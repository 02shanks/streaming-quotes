#!/usr/bin/env python3
"""Staged configuration sweep for choosing the system's default settings.

Running every knob against a generative model on a laptop GPU is intractable, so
the sweep is **staged** — which is also cleaner methodology (it isolates
retrieval quality from generation quality):

  Phase 1 — Retrieval sweep (fast, no LLM):
      embedders × modes × top_k × RRF sparse weight, scored against the golden
      set's exact relevant ids (precision / recall / F1 / nDCG, MRR diagnostic).
      The winner is picked on F1 — the LLM consumes top-k as an unordered set,
      so set quality matters more than ordering.

  Phase 2 — Generation sweep (slow, real LLM) on the winning retrieval config:
      chat_models × streaming_methods, scored on the full case suite for
      behavior / grounding / verbatim / injection / latency.

Everything is checkpointed to ``eval/results/`` so a killed run resumes without
repeating finished configs. Dropped configs (e.g. a reranker whose optional
dependency isn't installed) are logged, never silently skipped.

Usage:
    uv run python -m eval.sweep                 # full staged sweep
    uv run python -m eval.sweep --phase retrieval
    uv run python -m eval.sweep --quick         # small matrix for a smoke run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from eval.metrics import evaluate_retrieval_ids
from eval.run_eval import _aggregate, load_cases, run_case
from src.config import load_config
from src.indexer import FeedbackIndexer
from src.llm_client import RAGLLMClient
from src.retriever import FeedbackRetriever

RESULTS_DIR = Path(__file__).parent / "results"

# --- sweep matrix (defaults chosen per the assignment) ----------------------
EMBEDDERS = ["nomic-embed-text", "mxbai-embed-large", "bge-m3"]
# NOTE: "hybrid_rerank" is implemented, config-gated, and unit-tested, but is
# omitted from the benchmark matrix because the cross-encoder weights live on
# huggingface.co's cdn-lfs, which is unreachable in this locked-down
# environment (see REPORT.md). Add it back where HF weight downloads work.
MODES = ["dense", "hybrid"]
TOP_KS = [3, 5, 8]
# RRF sparse (BM25) weight for hybrid modes — 1.0 is equal-weight; lower values
# down-weight BM25's lexical signal (which can be noisy on short generic text).
SPARSE_WEIGHTS = [1.0, 0.3]
CHAT_MODELS = ["gemma3n:e4b", "gemma3:4b", "qwen3:8b"]
METHODS = ["segmented", "citation_first", "markdown"]

QUICK = {
    "embedders": ["nomic-embed-text", "bge-m3"],
    "modes": ["dense", "hybrid"],
    "top_ks": [5],
    "sparse_weights": [1.0],
    "chat_models": ["gemma3n:e4b"],
    "methods": ["segmented"],
}


def _index_path_for(embedder: str) -> Path:
    safe = embedder.replace(":", "_").replace("/", "_")
    return Path(f".chroma_{safe}")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def _ensure_index(embedder: str, data_dir: Path) -> Path:
    """Build a vector index for ``embedder`` if not already present."""
    path = _index_path_for(embedder)
    config = load_config()
    config.ollama.embed_model = embedder
    indexer = FeedbackIndexer(data_dir=data_dir, index_path=path, config=config)
    if indexer.collection.count() >= 1:
        _log(f"index for {embedder} already built ({indexer.collection.count()} docs)")
        return path
    _log(f"building index for {embedder} ...")
    count = await indexer.index_all()
    _log(f"  indexed {count} docs for {embedder}")
    return path


# ---------------------------------------------------------------------------
# Phase 1 — retrieval sweep
# ---------------------------------------------------------------------------


@dataclass
class RetrievalRow:
    embedder: str
    mode: str
    top_k: int
    precision: float
    recall: float
    f1: float
    mrr: float
    ndcg: float
    sparse_weight: float = 1.0
    reranker_ok: bool = True
    error: str = ""


async def _retrieval_eval(config, index_path, cases) -> dict:
    """Score retrieval against the golden set's exact relevant ids."""
    retriever = FeedbackRetriever(index_path=index_path, top_k=config.rag.top_k, config=config)
    scored = []
    for case in cases:
        for turn in case["turns"]:
            relevant = turn.get("relevant_ids") or []
            if not relevant:
                continue  # trap/adversarial/clarify: nothing to retrieve
            results = await retriever.search(turn["query"])
            scored.append(
                evaluate_retrieval_ids([r.record_id for r in results], relevant)
            )
    if not scored:
        return {"precision": 0, "recall": 0, "f1": 0, "mrr": 0, "ndcg": 0}
    return {
        "precision": round(mean(m.precision_at_k for m in scored), 4),
        "recall": round(mean(m.recall_at_k for m in scored), 4),
        "f1": round(mean(m.f1_at_k for m in scored), 4),
        "mrr": round(mean(m.mrr for m in scored), 4),
        "ndcg": round(mean(m.ndcg_at_k for m in scored), 4),
    }


async def phase_retrieval(matrix, cases, data_dir) -> list[RetrievalRow]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "retrieval_sweep.json"
    rows: list[RetrievalRow] = []
    done = set()
    if out_path.exists():
        for r in json.loads(out_path.read_text(encoding="utf-8")):
            rows.append(RetrievalRow(**r))
            done.add((r["embedder"], r["mode"], r["top_k"], r.get("sparse_weight", 1.0)))

    sparse_weights = matrix.get("sparse_weights", [1.0])

    for embedder in matrix["embedders"]:
        index_path = await _ensure_index(embedder, data_dir)
        for mode in matrix["modes"]:
            # sparse weight only matters for hybrid modes; dense uses one value.
            weights = sparse_weights if mode in ("hybrid", "hybrid_rerank") else [1.0]
            for top_k in matrix["top_ks"]:
                for sw in weights:
                    if (embedder, mode, top_k, sw) in done:
                        continue
                    config = load_config()
                    config.ollama.embed_model = embedder
                    config.rag.mode = mode
                    config.rag.top_k = top_k
                    config.rag.sparse_weight = sw
                    if mode == "hybrid_rerank":
                        config.rag.rerank.enabled = True
                    try:
                        config.validate()
                        metrics = await _retrieval_eval(config, index_path, cases)
                        row = RetrievalRow(embedder, mode, top_k, metrics["precision"],
                                           metrics["recall"], metrics["f1"], metrics["mrr"],
                                           metrics["ndcg"], sparse_weight=sw)
                    except Exception as exc:  # e.g. reranker extra missing / model dl failed
                        detail = f"{type(exc).__name__}: {exc}".strip().rstrip(":").strip()
                        row = RetrievalRow(embedder, mode, top_k, 0, 0, 0, 0, 0, sparse_weight=sw,
                                           reranker_ok=(mode != "hybrid_rerank"), error=detail[:200])
                        _log(f"  DROPPED {embedder}/{mode}/k={top_k}/sw={sw}: {detail}")
                    rows.append(row)
                    _log(f"  {embedder}/{mode}/k={top_k}/sw={sw}: F1={row.f1} recall={row.recall} P={row.precision} nDCG={row.ndcg}")
                    out_path.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    return rows


def _best_retrieval(rows: list[RetrievalRow]) -> RetrievalRow:
    ok = [r for r in rows if not r.error]
    # F1 first: the LLM sees top-k as an unordered set, so set quality
    # matters more than ordering; nDCG breaks ties.
    return max(ok, key=lambda r: (r.f1, r.recall, r.ndcg))


# ---------------------------------------------------------------------------
# Phase 2 — generation sweep on the winning retrieval config
# ---------------------------------------------------------------------------


async def phase_generation(best: RetrievalRow, matrix, cases, data_dir) -> list[dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "generation_sweep.json"
    rows: list[dict] = []
    done = set()
    if out_path.exists():
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        done = {(r["chat_model"], r["method"]) for r in rows}

    index_path = await _ensure_index(best.embedder, data_dir)

    for chat_model in matrix["chat_models"]:
        for method in matrix["methods"]:
            if (chat_model, method) in done:
                continue
            config = load_config()
            config.ollama.embed_model = best.embedder
            config.ollama.chat_model = chat_model
            config.rag.mode = best.mode
            config.rag.top_k = best.top_k
            config.rag.sparse_weight = best.sparse_weight
            if best.mode == "hybrid_rerank":
                config.rag.rerank.enabled = True
            config.generation.streaming_method = method
            config.logging.enabled = False
            config.validate()

            _log(f"generation: {chat_model} / {method} (embed={best.embedder}, mode={best.mode}, k={best.top_k})")
            t0 = time.perf_counter()
            retriever = FeedbackRetriever(index_path=index_path, top_k=best.top_k, config=config)
            llm = RAGLLMClient(config=config)
            try:
                case_results = []
                for case in cases:
                    case_results.append(await run_case(case, retriever, llm))
                agg = _aggregate(case_results)
                row = {"chat_model": chat_model, "method": method,
                       "embedder": best.embedder, "mode": best.mode, "top_k": best.top_k,
                       "elapsed_s": round(time.perf_counter() - t0, 1),
                       "aggregate": agg, "cases": case_results}
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}".strip().rstrip(":").strip()
                row = {"chat_model": chat_model, "method": method, "error": detail[:300]}
                _log(f"  DROPPED {chat_model}/{method}: {detail}")
            rows.append(row)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            if "aggregate" in row:
                a = row["aggregate"]
                _log(f"  done in {row['elapsed_s']}s: behavior={a['behavior_accuracy']:.0%} "
                     f"verbatim={a['mean_verbatim_accuracy']:.0%} ttft={a['latency']['mean_ttft_s']:.1f}s")
    return rows


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Staged config sweep")
    parser.add_argument("--phase", choices=["retrieval", "generation", "all"], default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cases", type=Path, default=None)
    parser.add_argument("--models", default=None, help="comma-separated chat models")
    parser.add_argument("--methods", default=None, help="comma-separated streaming methods")
    args = parser.parse_args()

    matrix = QUICK if args.quick else {
        "embedders": EMBEDDERS, "modes": MODES, "top_ks": TOP_KS,
        "sparse_weights": SPARSE_WEIGHTS,
        "chat_models": CHAT_MODELS, "methods": METHODS,
    }
    if args.models:
        matrix["chat_models"] = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.methods:
        matrix["methods"] = [m.strip() for m in args.methods.split(",") if m.strip()]

    cases = load_cases(args.cases)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase in ("retrieval", "all"):
        _log("=== PHASE 1: retrieval sweep ===")
        rows = await phase_retrieval(matrix, cases, args.data_dir)
        best = _best_retrieval(rows)
        (RESULTS_DIR / "best_retrieval.json").write_text(json.dumps(asdict(best), indent=2), encoding="utf-8")
        _log(f"BEST retrieval: {best.embedder}/{best.mode}/k={best.top_k}/sw={best.sparse_weight} (F1={best.f1} nDCG={best.ndcg})")

    if args.phase in ("generation", "all"):
        best_path = RESULTS_DIR / "best_retrieval.json"
        if not best_path.exists():
            _log("No best_retrieval.json; run the retrieval phase first.")
            return
        best = RetrievalRow(**json.loads(best_path.read_text(encoding="utf-8")))
        _log(f"=== PHASE 2: generation sweep on {best.embedder}/{best.mode}/k={best.top_k} ===")
        await phase_generation(best, matrix, cases, args.data_dir)

    _log("Sweep complete. See eval/results/*.json")


if __name__ == "__main__":
    asyncio.run(main())
