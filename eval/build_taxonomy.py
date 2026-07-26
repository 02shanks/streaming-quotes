#!/usr/bin/env python3
"""Derive a theme taxonomy over the whole corpus — the input to the golden set.

The v2 evaluation labelled relevance with keyword heuristics at *scoring* time,
which meant the "ground truth" was really a regex. This script instead does the
labelling once, up front and visibly: it loads all feedback pairs, buckets each
record into themes, and prints theme -> exact `feedback_record_id` lists. Those
lists are what `eval/golden_set.yaml` is curated from, so the golden set holds
**explicit ids** and the scorer does a plain set comparison.

Usage:
    uv run python -m eval.build_taxonomy                  # human-readable report
    uv run python -m eval.build_taxonomy --json out.json  # machine-readable
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data_utils import (
    extract_feedback_record_id,
    extract_record_content,
    extract_record_language,
    extract_summary_content,
)

# Theme -> substrings that mark a record as belonging to it. Deliberately broad;
# the output is a *candidate* list a human narrows into the golden set.
THEMES: dict[str, list[str]] = {
    "performance_slow_freeze": [
        "slow", "freeze", "freezes", "frozen", "lag", "crash", "hang", "stuck",
    ],
    "update_regression": [
        "update", "updated", "since", "used to", "was much better", "a year ago",
        "got worse", "now it",
    ],
    "pricing_subscription": [
        "pay", "paid", "price", "pricing", "subscription", "premium", "pro ",
        "pro version", "vip", "free", "charge", "trial", "refund", "expensive",
    ],
    "feature_request": [
        "add ", "please make", "spell checker", "resume", "give us", "could add",
        "hasn't released", "more free", "make it easier",
    ],
    "usability_ease": [
        "easy", "easier", "simple", "handling", "handle", "complicated",
        "difficult", "hard to", "convenient", "inconvenient", "know how to use",
    ],
    "bugs_functional": [
        "can't download", "doesn't appear", "inverted", "doesn't get fixed",
        "not appear", "still like before", "error", "not data-saving",
    ],
    "design_templates": [
        "design", "designs", "template", "templates", "aesthetic", "editing",
        "edit", "advertising", "ad.",
    ],
    "education_students": ["student", "students", "education", "institutional", "tasks"],
    "ads": ["without ads", "no ads", "ads"],
    "praise_generic": [
        "good", "nice", "great", "excellent", "best", "amazing", "love",
        "wonderful", "perfect", "superb", "recommend", "helpful", "useful",
    ],
}


def load_corpus(data_dir: Path) -> list[dict]:
    """Load every feedback pair as {record_id, summary, content, language}."""
    rows = []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        summary_file, record_file = d / "feedback_summary.json", d / "feedback_record.json"
        if not (summary_file.exists() and record_file.exists()):
            continue
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        record = json.loads(record_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "summary_dir_id": d.name,
                "record_id": extract_feedback_record_id(summary) or record.get("id", ""),
                "summary": extract_summary_content(summary) or "",
                "content": extract_record_content(record) or "",
                "language": extract_record_language(record) or "",
            }
        )
    return rows


def assign_themes(rows: list[dict]) -> dict[str, list[dict]]:
    """Bucket each record into every theme whose keywords it matches."""
    buckets: dict[str, list[dict]] = {name: [] for name in THEMES}
    for row in rows:
        haystack = f"{row['content']} {row['summary']}".lower()
        for theme, keywords in THEMES.items():
            if any(kw in haystack for kw in keywords):
                buckets[theme].append(row)
    return buckets


def main() -> None:
    # The corpus contains emoji; Windows consoles default to cp1252.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover
            pass

    parser = argparse.ArgumentParser(description="Build the corpus theme taxonomy")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--json", type=Path, default=None, help="write JSON here")
    parser.add_argument("--max-per-theme", type=int, default=40)
    args = parser.parse_args()

    rows = load_corpus(args.data_dir)
    buckets = assign_themes(rows)

    langs: dict[str, int] = {}
    for r in rows:
        langs[r["language"]] = langs.get(r["language"], 0) + 1

    print(f"corpus: {len(rows)} records | languages: {langs}\n")
    for theme, items in buckets.items():
        print(f"== {theme} ({len(items)}) ==")
        for row in items[: args.max_per_theme]:
            snippet = " ".join(row["content"].split())[:88]
            print(f"  {row['record_id']}  [{row['language']}]  {snippet}")
        print()

    uncategorized = [
        r for r in rows if not any(r in items for items in buckets.values())
    ]
    print(f"== uncategorized ({len(uncategorized)}) ==")
    for row in uncategorized:
        print(f"  {row['record_id']}  {' '.join(row['content'].split())[:88]}")

    if args.json:
        payload = {
            theme: [
                {"record_id": r["record_id"], "content": r["content"]} for r in items
            ]
            for theme, items in buckets.items()
        }
        args.json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
