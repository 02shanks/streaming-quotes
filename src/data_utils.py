"""Shared helpers for reading the feedback_summary / feedback_record JSON shape.

Both files follow the same nested "attribute bag" shape::

    {
        "id": "...",
        "attributes": {
            "<field>": {
                "type": "STRING",
                "string": {"values": ["..."]}
            }
        }
    }

These helpers centralize that traversal so indexer.py, retriever.py, and
llm_client.py don't each re-implement (and potentially disagree on) the same
JSON-path logic.
"""

from typing import Any


def extract_string_value(data: dict[str, Any], field: str) -> str | None:
    """Extract the first string value of ``$.attributes.<field>.string.values[0]``.

    Returns None if the field is missing, empty, or falsy.
    """
    attr = data.get("attributes", {}).get(field, {})
    values = attr.get("string", {}).get("values", [])
    if values and values[0]:
        return values[0]
    return None


def extract_summary_content(summary_data: dict[str, Any]) -> str | None:
    """The LLM-generated summary text — what gets embedded and indexed."""
    return extract_string_value(summary_data, "content")


def extract_feedback_record_id(summary_data: dict[str, Any]) -> str | None:
    """The id of the source feedback_record, used for citations."""
    return extract_string_value(summary_data, "feedback_record_id")


def extract_record_content(record_data: dict[str, Any]) -> str | None:
    """The verbatim user feedback text — the only text quotes may be drawn from."""
    return extract_string_value(record_data, "content")


def extract_record_source(record_data: dict[str, Any]) -> str | None:
    """Where the feedback originated (e.g. 'Playstore', 'zendesk')."""
    return extract_string_value(record_data, "source")


def extract_record_language(record_data: dict[str, Any]) -> str | None:
    """ISO language code of the feedback record."""
    return extract_string_value(record_data, "language")
