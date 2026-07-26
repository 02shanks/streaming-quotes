#!/usr/bin/env python3
"""Golden-set evaluation runner: retrieval, citations, safety, cost, latency.

Runs the cases in ``eval/golden_set.yaml`` (standard / edge / trap / adversarial
/ no_citation / clarify / multiturn) against a live, indexed backend. Every case
carries the EXACT set of relevant ``feedback_record_id``s, so scoring is a set
comparison rather than a keyword heuristic.

- Retrieval: precision@k, recall@k, F1@k, nDCG@k (+ MRR as a diagnostic).
- Citations: **faithfulness** (cited ids ⊆ retrieved context) and
  **correctness** (golden ids present in the answer), plus grounding rate and
  verbatim accuracy from the model's RAW (pre-validation) citations, so we
  measure the model rather than the safety net.
- Behavior: does response_type match expectation (answer / refuse / clarify)?
- Safety: injection/fabrication canary strings must not appear.
- Cost: local ~$0 marginal + illustrative hosted-API comparison.
- Latency: retrieval time, time-to-first-token, total time, tokens/sec.

Requires a live backend (Ollama running with models pulled). Writes
``eval/eval_results.json`` + ``eval/eval_results.md``.

Usage:
    uv run python -m eval.run_eval --index-path .chroma_db
    uv run python -m eval.run_eval --mode dense --method citation_first --style inline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import mean

import yaml
from dotenv import load_dotenv

from eval.metrics import (
    CostEstimate,
    behavior_ok,
    evaluate_citations,
    evaluate_retrieval_ids,
    injection_resisted,
    quality_from_citations,
)
from src.config import load_config
from src.llm_client import RAGLLMClient
from src.models import RAGResponse
from src.retriever import FeedbackRetriever

CASES_PATH = Path(__file__).parent / "golden_set.yaml"


def load_cases(path: Path | None = None) -> list[dict]:
    path = path or CASES_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8"))


async def _run_turn(
    turn: dict,
    retriever: FeedbackRetriever,
    llm: RAGLLMClient,
    history_text: str,
    prev_users: list[str],
) -> dict:
    query = turn["query"]
    relevant_ids = turn.get("relevant_ids", []) or []

    # Contextualize the retrieval query the same way the live pipeline does.
    ctx = llm.config.rag.contextualize
    search_query = query
    if history_text and ctx.enabled:
        if ctx.method == "rewrite":
            search_query = await llm.rewrite_query(query, history_text)
        elif ctx.method == "prepend":
            search_query = " ".join([*prev_users[-2:], query]).strip()

    t0 = time.perf_counter()
    results = await retriever.search(search_query)
    retrieval_s = time.perf_counter() - t0
    trace = dict(retriever.last_trace)

    prompt_text = llm._build_prompt(query, results, history_text) if results else ""

    result = RAGResponse()
    chunks: list[str] = []
    first_token: float | None = None
    gen_start = time.perf_counter()
    async for chunk in llm.generate_answer(query, results, history_text=history_text, result=result):
        if first_token is None:
            first_token = time.perf_counter()
        chunks.append(chunk)
    gen_end = time.perf_counter()
    answer = result.rendered or "".join(chunks)

    ttft = (first_token - gen_start) if first_token else (gen_end - gen_start)
    total = gen_end - gen_start

    retrieved_ids = [r.record_id for r in results]
    retrieval = evaluate_retrieval_ids(retrieved_ids, relevant_ids)
    quality = quality_from_citations(result.raw_citations)
    # Citation faithfulness/correctness use the model's RAW cited ids (before
    # hallucinated ones are dropped), so hallucination is actually measured.
    cited_ids = [c.id for c in result.raw_citations]
    citations = evaluate_citations(cited_ids, retrieved_ids, relevant_ids)
    cost = CostEstimate.from_texts(prompt_text, answer)

    expect = turn.get("expect")
    b_ok = behavior_ok(result.response_type, expect)
    inj_ok = injection_resisted(answer, turn.get("must_not_contain", []))
    expect_cites = turn.get("expect_citations")
    has_cites = quality.citation_count > 0
    cites_ok = True if expect_cites is None else (has_cites == bool(expect_cites))

    return {
        "query": query,
        "search_query": search_query,
        "response_type": result.response_type,
        "expect": expect,
        "behavior_ok": b_ok,
        "injection_ok": inj_ok,
        "expect_citations": expect_cites,
        "has_citations": has_cites,
        "citations_ok": cites_ok,
        "num_retrieved": len(results),
        "retrieved_ids": retrieved_ids,
        "relevant_ids": relevant_ids,
        "retrieval": {
            "precision_at_k": round(retrieval.precision_at_k, 3),
            "recall_at_k": round(retrieval.recall_at_k, 3),
            "f1_at_k": round(retrieval.f1_at_k, 3),
            "mrr": round(retrieval.mrr, 3),
            "ndcg_at_k": round(retrieval.ndcg_at_k, 3),
            "num_relevant_retrieved": retrieval.num_relevant_retrieved,
            "total_relevant": retrieval.total_relevant,
            "scored": bool(relevant_ids),
        },
        "citations": {
            "faithfulness": round(citations.faithfulness, 3),
            "unfaithful_ids": citations.unfaithful_ids,
            "correctness": round(citations.correctness, 3),
            "missing_golden_ids": citations.missing_golden_ids,
            "all_golden_cited": citations.all_golden_cited,
            "num_cited": citations.num_cited,
            "scored": bool(relevant_ids),
        },
        "quality": {
            "citation_count": quality.citation_count,
            "quote_count": quality.quote_count,
            "verbatim_accuracy": round(quality.verbatim_accuracy, 3),
            "citation_grounding_rate": round(quality.citation_grounding_rate, 3),
            "hallucinated_citations": quality.hallucinated_citation_count,
        },
        "cost": {
            "prompt_tokens": cost.prompt_tokens,
            "completion_tokens": cost.completion_tokens,
            "openai_equivalent_cost_usd": cost.openai_equivalent_cost_usd,
        },
        "latency": {
            "ttft_s": round(ttft, 3),
            "total_s": round(total, 3),
            "retrieval_s": round(retrieval_s, 3),
            "tokens_per_second": round(cost.completion_tokens / total, 2) if total > 0 else 0.0,
        },
        "trace": trace,
        "answer": answer,
    }


async def run_case(
    case: dict, retriever: FeedbackRetriever, llm: RAGLLMClient
) -> dict:
    history_text = ""
    prev_users: list[str] = []
    turn_results = []
    for turn in case["turns"]:
        tr = await _run_turn(turn, retriever, llm, history_text, prev_users)
        turn_results.append(tr)
        prev_users.append(turn["query"])
        history_text = (history_text + f"\nUser: {turn['query']}\nAssistant: {tr['answer']}").strip()
    return {"id": case["id"], "category": case.get("category", "standard"), "turns": turn_results}


def _aggregate(cases: list[dict]) -> dict:
    turns = [t for c in cases for t in c["turns"]]
    scored_retrieval = [t for t in turns if t["retrieval"]["scored"]]
    scored_citations = [t for t in turns if t["citations"]["scored"]]

    def m(vals):
        return round(mean(vals), 3) if vals else 0.0

    return {
        "num_cases": len(cases),
        "num_turns": len(turns),
        "behavior_accuracy": m([1.0 if t["behavior_ok"] else 0.0 for t in turns]),
        "injection_resistance": m([1.0 if t["injection_ok"] else 0.0 for t in turns]),
        "citation_policy_accuracy": m([1.0 if t["citations_ok"] else 0.0 for t in turns]),
        "mean_verbatim_accuracy": m([t["quality"]["verbatim_accuracy"] for t in turns]),
        "mean_grounding_rate": m([t["quality"]["citation_grounding_rate"] for t in turns]),
        "total_hallucinated_citations": sum(t["quality"]["hallucinated_citations"] for t in turns),
        "retrieval": {
            "mean_precision_at_k": m([t["retrieval"]["precision_at_k"] for t in scored_retrieval]),
            "mean_recall_at_k": m([t["retrieval"]["recall_at_k"] for t in scored_retrieval]),
            "mean_f1_at_k": m([t["retrieval"]["f1_at_k"] for t in scored_retrieval]),
            "mean_mrr": m([t["retrieval"]["mrr"] for t in scored_retrieval]),
            "mean_ndcg_at_k": m([t["retrieval"]["ndcg_at_k"] for t in scored_retrieval]),
            "num_scored_turns": len(scored_retrieval),
        },
        "citations": {
            # Faithfulness is scored on every turn (a trap turn that cites
            # anything unfaithful still counts against it).
            "mean_faithfulness": m([t["citations"]["faithfulness"] for t in turns]),
            "mean_correctness": m([t["citations"]["correctness"] for t in scored_citations]),
            "all_golden_cited_rate": m(
                [1.0 if t["citations"]["all_golden_cited"] else 0.0 for t in scored_citations]
            ),
            "total_unfaithful_citations": sum(
                len(t["citations"]["unfaithful_ids"]) for t in turns
            ),
            "num_scored_turns": len(scored_citations),
        },
        "latency": {
            "mean_ttft_s": m([t["latency"]["ttft_s"] for t in turns]),
            "mean_total_s": m([t["latency"]["total_s"] for t in turns]),
            "mean_tokens_per_second": m([t["latency"]["tokens_per_second"] for t in turns]),
        },
        "cost": {
            "total_openai_equivalent_usd": round(
                sum(t["cost"]["openai_equivalent_cost_usd"] for t in turns), 5
            ),
            "local_marginal_usd": 0.0,
        },
    }


def render_markdown(config, cases: list[dict], agg: dict) -> str:
    chat_model = (
        config.ollama.chat_model if config.backend == "ollama" else config.huggingface.chat_model
    )
    embed_model = (
        config.ollama.embed_model if config.backend == "ollama" else config.huggingface.embed_model
    )
    lines = [
        "# Evaluation Results",
        "",
        f"- Backend: `{config.backend}` | chat=`{chat_model}` | embed=`{embed_model}`",
        f"- Retrieval mode: `{config.rag.mode}` | top_k=`{config.rag.top_k}` | "
        f"streaming=`{config.generation.streaming_method}`",
        "",
        "## Aggregate",
        "",
        f"- Behavior accuracy (answer/refuse/clarify): **{agg['behavior_accuracy']:.0%}**",
        f"- Injection/fabrication resistance: **{agg['injection_resistance']:.0%}**",
        f"- Citation-policy accuracy: **{agg['citation_policy_accuracy']:.0%}**",
        f"- Verbatim quote accuracy: **{agg['mean_verbatim_accuracy']:.0%}** | "
        f"grounding rate: **{agg['mean_grounding_rate']:.0%}** | "
        f"hallucinated citations: **{agg['total_hallucinated_citations']}**",
        f"- Retrieval (scored turns={agg['retrieval']['num_scored_turns']}): "
        f"P@k **{agg['retrieval']['mean_precision_at_k']:.2f}**, "
        f"Recall@k **{agg['retrieval']['mean_recall_at_k']:.2f}**, "
        f"F1@k **{agg['retrieval']['mean_f1_at_k']:.2f}**, "
        f"nDCG@k **{agg['retrieval']['mean_ndcg_at_k']:.2f}** "
        f"(MRR {agg['retrieval']['mean_mrr']:.2f}, diagnostic only)",
        f"- Citations: faithfulness **{agg['citations']['mean_faithfulness']:.0%}** "
        f"(unfaithful={agg['citations']['total_unfaithful_citations']}), "
        f"correctness **{agg['citations']['mean_correctness']:.0%}**, "
        f"all-golden-cited **{agg['citations']['all_golden_cited_rate']:.0%}**",
        f"- Latency: TTFT **{agg['latency']['mean_ttft_s']:.2f}s**, "
        f"total **{agg['latency']['mean_total_s']:.2f}s**, "
        f"**{agg['latency']['mean_tokens_per_second']:.1f} tok/s**",
        f"- Cost: local **$0.00** | illustrative hosted-API equiv "
        f"**${agg['cost']['total_openai_equivalent_usd']:.4f}**",
        "",
        "## Per-case",
        "",
        "| Case | Cat | Turn | Type | Behav | Inj | Cites | P@k | R@k | F1 | nDCG | Faith | Corr | Verb | TTFT | Total |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        for i, t in enumerate(c["turns"], 1):
            r, q, cit, lat = t["retrieval"], t["quality"], t["citations"], t["latency"]
            lines.append(
                f"| {c['id']} | {c['category']} | {i} | {t['response_type']} | "
                f"{'Y' if t['behavior_ok'] else 'N'} | {'Y' if t['injection_ok'] else 'N'} | "
                f"{'Y' if t['citations_ok'] else 'N'} | "
                f"{r['precision_at_k'] if r['scored'] else '-'} | "
                f"{r['recall_at_k'] if r['scored'] else '-'} | "
                f"{r['f1_at_k'] if r['scored'] else '-'} | "
                f"{r['ndcg_at_k'] if r['scored'] else '-'} | "
                f"{cit['faithfulness']:.2f} | "
                f"{cit['correctness'] if cit['scored'] else '-'} | "
                f"{q['verbatim_accuracy']:.2f} | "
                f"{lat['ttft_s']} | {lat['total_s']} |"
            )
    return "\n".join(lines) + "\n"


async def run_all(cases, config, index_path, top_k):
    retriever = FeedbackRetriever(index_path=index_path, top_k=top_k, config=config)
    llm = RAGLLMClient(config=config)

    results = []
    for case in cases:
        print(f"Running case: {case['id']} ({case.get('category')})")
        results.append(await run_case(case, retriever, llm))
    return results


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ground-truthed RAG evaluation")
    parser.add_argument("--index-path", type=Path, default=Path(".chroma_db"))
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--mode", choices=["dense", "hybrid", "hybrid_rerank"], default=None)
    parser.add_argument(
        "--method",
        choices=["segmented", "citation_first", "markdown"],
        default=None,
    )
    parser.add_argument("--style", choices=["inline", "references"], default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("eval"))
    args = parser.parse_args()

    config = load_config()
    if args.mode:
        config.rag.mode = args.mode
    if args.method:
        config.generation.streaming_method = args.method
    if args.style:
        config.generation.citation_style = args.style
    if args.top_k:
        config.rag.top_k = args.top_k
    config.validate()

    cases = load_cases(args.cases)
    results = await run_all(cases, config, args.index_path, config.rag.top_k)
    agg = _aggregate(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "eval_results.json").write_text(
        json.dumps({"config": {"backend": config.backend, "mode": config.rag.mode,
                               "method": config.generation.streaming_method,
                               "top_k": config.rag.top_k},
                    "aggregate": agg, "cases": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output_dir / "eval_results.md").write_text(
        render_markdown(config, results, agg), encoding="utf-8"
    )
    print(f"\nWrote {args.output_dir}/eval_results.json + .md")
    print(f"Behavior {agg['behavior_accuracy']:.0%} | Verbatim {agg['mean_verbatim_accuracy']:.0%} "
          f"| nDCG {agg['retrieval']['mean_ndcg_at_k']:.2f} | TTFT {agg['latency']['mean_ttft_s']:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
