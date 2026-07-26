"""Tests for eval.metrics — pure functions, no live backend required."""

from eval.metrics import (
    AggregateLatency,
    CostEstimate,
    LatencyResult,
    estimate_tokens,
    evaluate_quality,
    extract_blockquotes,
    extract_citation_markers,
    is_verbatim_substring,
)


class TestExtractCitationMarkers:
    def test_finds_single_marker(self):
        answer = "Users report crashes [rec-abc123]."
        assert extract_citation_markers(answer) == ["rec-abc123"]

    def test_finds_multiple_markers(self):
        answer = "Issue one [rec-1]. Issue two [rec-2]."
        assert extract_citation_markers(answer) == ["rec-1", "rec-2"]

    def test_no_markers_returns_empty(self):
        assert extract_citation_markers("No citations here.") == []

    def test_ignores_short_bracket_content(self):
        # e.g. markdown checkboxes "[x]" shouldn't be mistaken for citations.
        assert extract_citation_markers("- [x] done") == []


class TestExtractBlockquotes:
    def test_finds_single_blockquote(self):
        answer = '> "exact quote here" — rec-abc123'
        assert extract_blockquotes(answer) == [("exact quote here", "rec-abc123")]

    def test_finds_multiple_blockquotes(self):
        answer = (
            'Some text.\n> "first quote" — rec-1\n\nMore text.\n> "second quote" — rec-2'
        )
        assert extract_blockquotes(answer) == [
            ("first quote", "rec-1"),
            ("second quote", "rec-2"),
        ]

    def test_no_blockquotes_returns_empty(self):
        assert extract_blockquotes("Just prose, no quotes.") == []


class TestIsVerbatimSubstring:
    def test_exact_match(self):
        assert is_verbatim_substring("hello world", "well, hello world indeed")

    def test_case_insensitive(self):
        assert is_verbatim_substring("Hello World", "hello world is here")

    def test_whitespace_tolerant(self):
        assert is_verbatim_substring("hello   world", "hello world")

    def test_paraphrase_does_not_match(self):
        assert not is_verbatim_substring("greetings earth", "hello world")

    def test_empty_quote_is_false(self):
        assert not is_verbatim_substring("", "hello world")

    def test_empty_source_is_false(self):
        assert not is_verbatim_substring("hello", "")


class TestEvaluateQuality:
    def test_all_quotes_verbatim_and_grounded(self):
        answer = (
            "Users report crashes [rec-1]\n"
            '> "the app crashes on upload" — rec-1\n'
        )
        records = {"rec-1": "Honestly, the app crashes on upload every single time."}
        report = evaluate_quality(answer, records)

        assert report.citation_ids == ["rec-1"]
        assert report.verbatim_accuracy == 1.0
        assert report.citation_grounding_rate == 1.0
        assert report.hallucinated_citations == []
        assert report.has_inline_quotes is True

    def test_detects_hallucinated_citation(self):
        answer = "Users report crashes [rec-999]"
        records = {"rec-1": "some verbatim content"}
        report = evaluate_quality(answer, records)

        assert report.hallucinated_citations == ["rec-999"]
        assert report.citation_grounding_rate == 0.0

    def test_detects_non_verbatim_quote(self):
        answer = 'Users are unhappy [rec-1]\n> "totally made up quote" — rec-1'
        records = {"rec-1": "the actual verbatim feedback text"}
        report = evaluate_quality(answer, records)

        assert report.verbatim_accuracy == 0.0
        assert report.quotes[0].verified_verbatim is False

    def test_no_citations_is_vacuously_perfect_but_flagged_by_caller(self):
        answer = "Users are generally happy with the product."
        report = evaluate_quality(answer, {"rec-1": "some text"})

        assert report.citation_count == 0
        assert report.verbatim_accuracy == 1.0  # vacuous
        assert report.has_inline_quotes is False

    def test_citation_without_blockquote_is_tracked(self):
        answer = "Users mention pricing concerns [rec-1] and [rec-2]"
        records = {"rec-1": "text1", "rec-2": "text2"}
        report = evaluate_quality(answer, records)

        assert report.unquoted_but_cited == 2

    def test_mixed_quality_report(self):
        answer = (
            "Multiple issues found.\n"
            "Crashes are common [rec-1]\n"
            '> "app crashes constantly" — rec-1\n'
            "Pricing complaints too [rec-2]\n"
            '> "this fake quote does not exist" — rec-2\n'
            "Unverifiable claim [rec-999]"
        )
        records = {
            "rec-1": "yes the app crashes constantly on my phone",
            "rec-2": "I really like the pricing structure honestly",
        }
        report = evaluate_quality(answer, records)

        assert report.citation_count == 3
        assert report.quote_count == 2
        assert report.hallucinated_citations == ["rec-999"]
        # 1 of 2 quotes verbatim
        assert abs(report.verbatim_accuracy - 0.5) < 1e-9
        # 2 of 3 citations grounded
        assert abs(report.citation_grounding_rate - (2 / 3)) < 1e-9


class TestEstimateTokens:
    def test_roughly_four_chars_per_token(self):
        text = "a" * 40
        assert estimate_tokens(text) == 10

    def test_empty_string_returns_at_least_one(self):
        assert estimate_tokens("") == 1


class TestCostEstimate:
    def test_from_texts_computes_openai_equivalent(self):
        cost = CostEstimate.from_texts(prompt_text="a" * 4000, completion_text="b" * 400)
        assert cost.prompt_tokens == 1000
        assert cost.completion_tokens == 100
        assert cost.local_marginal_cost_usd == 0.0
        assert cost.openai_equivalent_cost_usd > 0

    def test_local_cost_always_zero_marginal(self):
        cost = CostEstimate.from_texts("x" * 100, "y" * 100)
        assert cost.local_marginal_cost_usd == 0.0


class TestLatency:
    def test_tokens_per_second(self):
        result = LatencyResult(
            time_to_first_token_s=0.5, total_time_s=2.0, completion_tokens=100
        )
        assert result.tokens_per_second == 50.0

    def test_zero_total_time_avoids_division_error(self):
        result = LatencyResult(
            time_to_first_token_s=0.0, total_time_s=0.0, completion_tokens=10
        )
        assert result.tokens_per_second == 0.0

    def test_aggregate_latency_means(self):
        agg = AggregateLatency()
        agg.add(LatencyResult(0.5, 2.0, 100))
        agg.add(LatencyResult(1.5, 4.0, 100))

        assert agg.mean_ttft_s == 1.0
        assert agg.mean_total_s == 3.0
        assert abs(agg.mean_tokens_per_second - ((50.0 + 25.0) / 2)) < 1e-9

    def test_empty_aggregate_returns_zeroes(self):
        agg = AggregateLatency()
        assert agg.mean_ttft_s == 0.0
        assert agg.mean_total_s == 0.0
        assert agg.mean_tokens_per_second == 0.0
