"""Tests for src.data_utils — pure functions, no mocking needed."""

from src.data_utils import (
    extract_feedback_record_id,
    extract_record_content,
    extract_record_language,
    extract_record_source,
    extract_string_value,
    extract_summary_content,
)


class TestExtractStringValue:
    def test_valid_value(self):
        data = {"attributes": {"foo": {"string": {"values": ["bar"]}}}}
        assert extract_string_value(data, "foo") == "bar"

    def test_missing_field(self):
        assert extract_string_value({"attributes": {}}, "foo") is None

    def test_missing_attributes(self):
        assert extract_string_value({}, "foo") is None

    def test_empty_values_list(self):
        data = {"attributes": {"foo": {"string": {"values": []}}}}
        assert extract_string_value(data, "foo") is None

    def test_empty_string_value(self):
        data = {"attributes": {"foo": {"string": {"values": [""]}}}}
        assert extract_string_value(data, "foo") is None

    def test_takes_first_value(self):
        data = {"attributes": {"foo": {"string": {"values": ["first", "second"]}}}}
        assert extract_string_value(data, "foo") == "first"


class TestSummaryExtractors:
    def test_extract_summary_content(self, sample_summary_data):
        assert (
            extract_summary_content(sample_summary_data)
            == "The app keeps crashing when I try to upload photos."
        )

    def test_extract_feedback_record_id(self, sample_summary_data):
        assert extract_feedback_record_id(sample_summary_data) == "record-001"

    def test_missing_data_returns_none(self):
        assert extract_summary_content({}) is None
        assert extract_feedback_record_id({}) is None


class TestRecordExtractors:
    def test_extract_record_content(self, sample_record_data):
        assert (
            extract_record_content(sample_record_data)
            == "Every time I upload a photo the app just crashes, so frustrating!"
        )

    def test_extract_record_source(self, sample_record_data):
        assert extract_record_source(sample_record_data) == "zendesk"

    def test_extract_record_language(self, sample_record_data):
        assert extract_record_language(sample_record_data) == "en"

    def test_missing_data_returns_none(self):
        assert extract_record_content({}) is None
        assert extract_record_source({}) is None
        assert extract_record_language({}) is None
