"""Loader for the externalized prompt files under ``prompts/``.

Prompts live as plain text files (one concern per file) rather than as string
literals buried in ``llm_client.py`` — so they can be read, diffed, and version-
controlled in one place without touching Python. Files are read once and cached.
"""

from functools import lru_cache
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Return the text of ``prompts/<name>.txt`` (trailing newline stripped).

    ``name`` is the bare stem, e.g. ``load_prompt("system_segmented")``.
    """
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {path}. Available: "
            f"{sorted(p.stem for p in _PROMPTS_DIR.glob('*.txt'))}"
        )
    return path.read_text(encoding="utf-8").rstrip("\n")


# Stable stem constants so callers don't pass raw strings around.
SYSTEM_SEGMENTED = "system_segmented"
SYSTEM_CITATION_FIRST = "system_citation_first"
SYSTEM_MARKDOWN = "system_markdown"
QUERY_REWRITE = "query_rewrite"
SUMMARIZE_HISTORY = "summarize_history"
