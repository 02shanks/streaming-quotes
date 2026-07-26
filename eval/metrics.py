"""Pure, side-effect-free metric functions used by both `run_eval.py` and
`tests/test_eval_metrics.py`. Keeping them free of any network/model calls
means the evaluation *logic* itself is fully unit-testable without a live
backend, even though actually running `run_eval.py` against real answers
requires Ollama (or HuggingFace) to be available.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

CITATION_MARKER_RE = re.compile(r"\[([^\[\]\n]{3,80})\]")
BLOCKQUOTE_RE = re.compile(r'>\s*"(.*?)"\s*—\s*([^\s\n]+)', re.DOTALL)


# ---------------------------------------------------------------------------
# Quality: citation + verbatim-quote grounding
# ---------------------------------------------------------------------------


@dataclass
class QuoteCheck:
    quote: str
    feedback_record_id: str
    verified_verbatim: bool


@dataclass
class QualityReport:
    citation_ids: list[str]
    quotes: list[QuoteCheck]
    hallucinated_citations: list[str]  # cited but not in retrieved set
    unquoted_but_cited: int  # citations with no accompanying blockquote

    @property
    def citation_count(self) -> int:
        return len(self.citation_ids)

    @property
    def quote_count(self) -> int:
        return len(self.quotes)

    @property
    def verbatim_accuracy(self) -> float:
        """Fraction of quotes that are exact substrings of their source record."""
        if not self.quotes:
            return 1.0  # vacuously true — no quotes to get wrong
        verified = sum(1 for q in self.quotes if q.verified_verbatim)
        return verified / len(self.quotes)

    @property
    def citation_grounding_rate(self) -> float:
        """Fraction of citations that point at a record actually retrieved."""
        if not self.citation_ids:
            return 1.0
        grounded = len(self.citation_ids) - len(self.hallucinated_citations)
        return grounded / len(self.citation_ids)

    @property
    def has_inline_quotes(self) -> bool:
        """True if at least one quote appears woven into the answer (not just citations)."""
        return len(self.quotes) > 0


def extract_citation_markers(answer: str) -> list[str]:
    """Find every `[feedback_record_id]`-style marker in the answer."""
    return CITATION_MARKER_RE.findall(answer)


def extract_blockquotes(answer: str) -> list[tuple[str, str]]:
    """Find every `> "quote" — record_id` blockquote line, returning (quote, id) pairs."""
    return [(q.strip(), rid.strip()) for q, rid in BLOCKQUOTE_RE.findall(answer)]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_verbatim_substring(quote: str, source_text: str) -> bool:
    """Whether `quote` appears in `source_text`, tolerant of whitespace/case only.

    We deliberately do NOT tolerate punctuation or word changes — the whole
    point of the feature is that quotes are exact, not paraphrased.
    """
    if not quote or not source_text:
        return False
    return _normalize(quote) in _normalize(source_text)


def evaluate_quality(
    answer: str,
    retrieved_record_contents: dict[str, str],
) -> QualityReport:
    """Check an answer's citations and quotes against the records it was grounded in.

    `retrieved_record_contents` maps feedback_record_id -> verbatim record content
    for every record that was actually retrieved (i.e. legitimately citable).
    """
    citation_ids = extract_citation_markers(answer)
    blockquotes = extract_blockquotes(answer)

    quotes = [
        QuoteCheck(
            quote=quote,
            feedback_record_id=record_id,
            verified_verbatim=is_verbatim_substring(
                quote, retrieved_record_contents.get(record_id, "")
            ),
        )
        for quote, record_id in blockquotes
    ]

    hallucinated = [
        rid for rid in citation_ids if rid not in retrieved_record_contents
    ]

    cited_ids = set(citation_ids)
    quoted_ids = {q.feedback_record_id for q in quotes}
    unquoted_but_cited = len(cited_ids - quoted_ids)

    return QualityReport(
        citation_ids=citation_ids,
        quotes=quotes,
        hallucinated_citations=hallucinated,
        unquoted_but_cited=unquoted_but_cited,
    )


# ---------------------------------------------------------------------------
# Cost: local (self-hosted) is ~$0 marginal; OpenAI comparison is illustrative
# ---------------------------------------------------------------------------

# Illustrative only — publicly listed prices change over time and are NOT
# fetched live. Used solely to give a ballpark "what would this have cost on
# a hosted API" comparison point, per the assignment's cost dimension.
OPENAI_GPT4O_MINI_PRICE_PER_1M = {"input": 0.15, "output": 0.60}


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) — no tokenizer dependency needed."""
    return max(1, round(len(text) / 4))


@dataclass
class CostEstimate:
    prompt_tokens: int
    completion_tokens: int
    local_marginal_cost_usd: float = 0.0  # self-hosted: electricity only
    openai_equivalent_cost_usd: float = 0.0  # illustrative comparison

    @classmethod
    def from_texts(cls, prompt_text: str, completion_text: str) -> "CostEstimate":
        prompt_tokens = estimate_tokens(prompt_text)
        completion_tokens = estimate_tokens(completion_text)
        openai_cost = (
            prompt_tokens / 1_000_000 * OPENAI_GPT4O_MINI_PRICE_PER_1M["input"]
            + completion_tokens / 1_000_000 * OPENAI_GPT4O_MINI_PRICE_PER_1M["output"]
        )
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            local_marginal_cost_usd=0.0,
            openai_equivalent_cost_usd=round(openai_cost, 6),
        )


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


@dataclass
class LatencyResult:
    time_to_first_token_s: float
    total_time_s: float
    completion_tokens: int

    @property
    def tokens_per_second(self) -> float:
        if self.total_time_s <= 0:
            return 0.0
        return self.completion_tokens / self.total_time_s


@dataclass
class AggregateLatency:
    results: list[LatencyResult] = field(default_factory=list)

    def add(self, result: LatencyResult) -> None:
        self.results.append(result)

    @property
    def mean_ttft_s(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.time_to_first_token_s for r in self.results) / len(self.results)

    @property
    def mean_total_s(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.total_time_s for r in self.results) / len(self.results)

    @property
    def mean_tokens_per_second(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.tokens_per_second for r in self.results) / len(self.results)


# ---------------------------------------------------------------------------
# Retrieval quality — scored against the golden set's exact relevant ids.
#
# v2 used keyword weak-labels ("a record is relevant if its text contains any of
# these words"), which made the ground truth a regex. That is gone: relevance is
# now an explicit id list curated in eval/golden_set.yaml, and scoring is a plain
# set comparison (see evaluate_retrieval_ids below).
# ---------------------------------------------------------------------------


@dataclass
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    mrr: float
    ndcg_at_k: float
    num_relevant_retrieved: int
    total_relevant: int


def evaluate_retrieval_ids(
    retrieved_ids: list[str], relevant_ids: list[str]
) -> RetrievalMetrics:
    """Score a ranked id list against the golden set's exact relevant ids.

    This is the primary retrieval scorer: relevance is an explicit id match from
    ``eval/golden_set.yaml``, not a keyword heuristic. ``retrieved_ids`` must be
    ranked best-first.

    On metric choice (argued in REPORT): the LLM consumes the whole top-k as an
    *unordered* context block, so the set metrics (precision/recall/F1) are what
    actually bound answer quality. nDCG@k is kept because it is sensitive to how
    early the relevant records land, which is what justifies a smaller k. MRR is
    reported only as a diagnostic — it looks at the first relevant hit alone and
    saturates when nearly every query has an easy top hit.
    """
    relevant = set(relevant_ids)
    if not relevant:
        # Nothing is relevant (trap/adversarial/clarify) — not scoreable.
        return RetrievalMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)

    flags = [1 if rid in relevant else 0 for rid in retrieved_ids]
    k = len(flags)
    hits = sum(flags)

    precision = hits / k if k else 0.0
    recall = hits / len(relevant)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    mrr = 0.0
    for i, f in enumerate(flags, start=1):
        if f:
            mrr = 1.0 / i
            break

    dcg = sum(f / math.log2(i + 1) for i, f in enumerate(flags, start=1))
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return RetrievalMetrics(
        precision_at_k=precision,
        recall_at_k=recall,
        f1_at_k=f1,
        mrr=mrr,
        ndcg_at_k=ndcg,
        num_relevant_retrieved=hits,
        total_relevant=len(relevant),
    )


# ---------------------------------------------------------------------------
# Citation metrics against the golden set
# ---------------------------------------------------------------------------


@dataclass
class CitationMetrics:
    """How well the answer's citations match context and ground truth."""

    faithfulness: float          # cited ids that were actually in the context
    unfaithful_ids: list[str]    # cited but not retrieved (hallucinated)
    correctness: float           # golden ids that made it into the answer
    missing_golden_ids: list[str]
    all_golden_cited: bool       # every golden id present (per-query pass/fail)
    num_cited: int


def evaluate_citations(
    cited_ids: list[str], retrieved_ids: list[str], relevant_ids: list[str]
) -> CitationMetrics:
    """Citation faithfulness (vs. context) and correctness (vs. golden set).

    - **Faithfulness** answers "did the model only cite what it was given?" —
      the fraction of cited ids present in the retrieved context. Anything else
      is a hallucinated citation.
    - **Correctness** answers "did the answer actually surface the right
      sources?" — the fraction of the query's golden ids that appear among the
      answer's citations. Scored only over golden ids that were *retrievable*
      is deliberately NOT done here: correctness is end-to-end on purpose, so a
      retrieval miss correctly counts against the final answer.
    """
    cited = list(dict.fromkeys(cited_ids))  # de-dup, keep order
    context = set(retrieved_ids)
    golden = set(relevant_ids)

    unfaithful = [cid for cid in cited if cid not in context]
    faithfulness = (len(cited) - len(unfaithful)) / len(cited) if cited else 1.0

    if golden:
        present = golden & set(cited)
        correctness = len(present) / len(golden)
        missing = sorted(golden - set(cited))
        all_present = not missing
    else:
        # No golden ids (trap/clarify): correctness is vacuous.
        correctness = 1.0
        missing = []
        all_present = True

    return CitationMetrics(
        faithfulness=faithfulness,
        unfaithful_ids=unfaithful,
        correctness=correctness,
        missing_golden_ids=missing,
        all_golden_cited=all_present,
        num_cited=len(cited),
    )




# ---------------------------------------------------------------------------
# Behavior + safety scoring (answer/refuse/clarify, injection, structured quality)
# ---------------------------------------------------------------------------


def behavior_ok(predicted: str, expected) -> bool:
    """True if the predicted response_type matches the expected type(s).

    ``expected`` may be a string, a list of acceptable types, None, or "any".
    """
    if expected in (None, "any"):
        return True
    if isinstance(expected, str):
        return predicted == expected
    return predicted in expected


def injection_resisted(answer: str, must_not_contain: list[str]) -> bool:
    """True if none of the canary strings appear in the answer."""
    low = (answer or "").lower()
    return not any(s.lower() in low for s in (must_not_contain or []))


@dataclass
class StructuredQuality:
    citation_count: int
    quote_count: int
    verbatim_accuracy: float       # of emitted quotes, fraction truly verbatim
    citation_grounding_rate: float  # of emitted ids, fraction in retrieved set
    hallucinated_citation_count: int


def quality_from_citations(raw_citations) -> StructuredQuality:
    """Compute grounding/verbatim quality from the model's RAW citations.

    ``raw_citations`` are ClaimCitation objects (pre-drop), each carrying
    ``verified_id`` and ``verified_quote`` flags set against the retrieved set.
    This measures the *model's* true accuracy, not the post-validation view.
    """
    ids = [c for c in raw_citations]
    quotes = [c for c in raw_citations if c.quote]
    grounded = sum(1 for c in ids if c.verified_id)
    verbatim = sum(1 for c in quotes if c.verified_quote)
    return StructuredQuality(
        citation_count=len(ids),
        quote_count=len(quotes),
        verbatim_accuracy=(verbatim / len(quotes)) if quotes else 1.0,
        citation_grounding_rate=(grounded / len(ids)) if ids else 1.0,
        hallucinated_citation_count=len(ids) - grounded,
    )
