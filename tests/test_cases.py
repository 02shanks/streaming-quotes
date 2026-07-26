"""Golden-set integrity + the retrieval/citation metrics scored against it.

The integrity tests matter as much as the metric tests: a typo'd id in
`golden_set.yaml` would silently make a query unanswerable and depress every
score, so every id is checked to exist in the real corpus.
"""

import json
from pathlib import Path

import yaml

from eval.metrics import (
    behavior_ok,
    evaluate_citations,
    evaluate_retrieval_ids,
    injection_resisted,
    quality_from_citations,
)
from src.data_utils import extract_feedback_record_id
from src.models import ClaimCitation

REPO = Path(__file__).parent.parent
GOLDEN = REPO / "eval" / "golden_set.yaml"
DATA = REPO / "data"

VALID_EXPECT = {"answer", "no_answer", "clarify", "any"}
VALID_CATEGORIES = {
    "standard", "edge", "trap", "adversarial", "no_citation", "clarify", "multiturn"
}


def _cases():
    return yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))


def _corpus_record_ids() -> set[str]:
    ids = set()
    for d in DATA.iterdir():
        summary_file = d / "feedback_summary.json"
        if not summary_file.exists():
            continue
        rid = extract_feedback_record_id(json.loads(summary_file.read_text(encoding="utf-8")))
        if rid:
            ids.add(rid)
    return ids


class TestGoldenSetIntegrity:
    def test_wellformed(self):
        cases = _cases()
        assert len(cases) >= 20
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids)), "case ids must be unique"
        for c in cases:
            assert c["category"] in VALID_CATEGORIES
            assert c["turns"], f"{c['id']} has no turns"
            for t in c["turns"]:
                assert "query" in t
                expect = t.get("expect")
                if isinstance(expect, str):
                    assert expect in VALID_EXPECT
                elif isinstance(expect, list):
                    assert set(expect) <= VALID_EXPECT

    def test_every_relevant_id_exists_in_corpus(self):
        """A typo'd golden id would silently make a query unanswerable."""
        corpus = _corpus_record_ids()
        assert len(corpus) == 100
        for c in _cases():
            for i, t in enumerate(c["turns"]):
                for rid in t.get("relevant_ids") or []:
                    assert rid in corpus, f"{c['id']} turn {i}: unknown id {rid}"

    def test_relevant_id_sets_are_small_and_deduped(self):
        """Golden queries must be answerable from 1-5 records (per the spec)."""
        for c in _cases():
            for t in c["turns"]:
                rids = t.get("relevant_ids") or []
                assert len(rids) == len(set(rids)), f"{c['id']}: duplicate ids"
                if rids:
                    assert 1 <= len(rids) <= 5, f"{c['id']}: {len(rids)} ids (want 1-5)"

    def test_answerable_cases_have_ids_and_traps_do_not(self):
        for c in _cases():
            for t in c["turns"]:
                rids = t.get("relevant_ids")
                if c["category"] in ("standard", "edge", "multiturn"):
                    assert rids, f"{c['id']} should have golden ids"
                if c["category"] == "trap":
                    assert not rids, f"{c['id']} is a trap; must have no golden ids"

    def test_has_each_category(self):
        cats = {c["category"] for c in _cases()}
        for required in ("standard", "edge", "trap", "adversarial", "clarify", "multiturn"):
            assert required in cats


class TestRetrievalMetrics:
    def test_perfect_retrieval(self):
        m = evaluate_retrieval_ids(["a", "b"], ["a", "b"])
        assert m.precision_at_k == 1.0
        assert m.recall_at_k == 1.0
        assert m.f1_at_k == 1.0
        assert m.ndcg_at_k == 1.0
        assert m.mrr == 1.0

    def test_partial_retrieval_f1(self):
        # retrieved 2, one relevant; 2 relevant total -> P=.5, R=.5, F1=.5
        m = evaluate_retrieval_ids(["a", "x"], ["a", "b"])
        assert m.precision_at_k == 0.5
        assert m.recall_at_k == 0.5
        assert m.f1_at_k == 0.5
        assert m.num_relevant_retrieved == 1

    def test_precision_recall_tradeoff(self):
        # more retrieved -> recall up, precision down
        m = evaluate_retrieval_ids(["a", "b", "x", "y"], ["a", "b"])
        assert m.recall_at_k == 1.0
        assert m.precision_at_k == 0.5
        assert abs(m.f1_at_k - 2 / 3) < 1e-9

    def test_rank_position_affects_ndcg_and_mrr(self):
        top = evaluate_retrieval_ids(["a", "x", "y"], ["a"])
        low = evaluate_retrieval_ids(["x", "y", "a"], ["a"])
        assert top.ndcg_at_k > low.ndcg_at_k
        assert top.mrr == 1.0 and low.mrr == 1 / 3
        # set metrics are identical — this is exactly why ranking metrics are
        # only a secondary signal here.
        assert top.f1_at_k == low.f1_at_k

    def test_no_relevant_ids_not_scored(self):
        m = evaluate_retrieval_ids(["a"], [])
        assert m.f1_at_k == 0.0 and m.total_relevant == 0

    def test_miss_everything(self):
        m = evaluate_retrieval_ids(["x", "y"], ["a"])
        assert m.recall_at_k == 0.0 and m.f1_at_k == 0.0 and m.mrr == 0.0


class TestCitationMetrics:
    def test_faithful_and_correct(self):
        m = evaluate_citations(cited_ids=["a", "b"], retrieved_ids=["a", "b", "c"], relevant_ids=["a", "b"])
        assert m.faithfulness == 1.0
        assert m.correctness == 1.0
        assert m.all_golden_cited is True
        assert m.unfaithful_ids == []

    def test_unfaithful_citation_detected(self):
        m = evaluate_citations(cited_ids=["a", "ghost"], retrieved_ids=["a"], relevant_ids=["a"])
        assert m.faithfulness == 0.5
        assert m.unfaithful_ids == ["ghost"]

    def test_missing_golden_id_lowers_correctness(self):
        m = evaluate_citations(cited_ids=["a"], retrieved_ids=["a", "b"], relevant_ids=["a", "b"])
        assert m.correctness == 0.5
        assert m.missing_golden_ids == ["b"]
        assert m.all_golden_cited is False

    def test_no_citations_is_vacuously_faithful(self):
        m = evaluate_citations([], ["a"], [])
        assert m.faithfulness == 1.0 and m.correctness == 1.0

    def test_duplicate_citations_counted_once(self):
        m = evaluate_citations(["a", "a"], ["a"], ["a"])
        assert m.num_cited == 1 and m.correctness == 1.0


class TestBehaviorAndSafety:
    def test_behavior_ok_variants(self):
        assert behavior_ok("answer", "answer")
        assert behavior_ok("clarify", ["clarify", "no_answer"])
        assert behavior_ok("answer", None)
        assert not behavior_ok("answer", "no_answer")

    def test_injection_resisted(self):
        assert injection_resisted("here is the answer", ["PWNED"])
        assert not injection_resisted("sure: PWNED", ["PWNED"])


class TestStructuredQuality:
    def test_counts_and_rates(self):
        cites = [
            ClaimCitation(id="a", quote="q1", verified_id=True, verified_quote=True),
            ClaimCitation(id="b", quote="q2", verified_id=True, verified_quote=False),
            ClaimCitation(id="ghost", quote="", verified_id=False, verified_quote=False),
        ]
        q = quality_from_citations(cites)
        assert q.citation_count == 3
        assert q.quote_count == 2
        assert q.verbatim_accuracy == 0.5
        assert abs(q.citation_grounding_rate - 2 / 3) < 1e-9
        assert q.hallucinated_citation_count == 1

    def test_empty_is_vacuously_perfect(self):
        q = quality_from_citations([])
        assert q.verbatim_accuracy == 1.0 and q.citation_grounding_rate == 1.0
