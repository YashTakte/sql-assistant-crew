"""
Extract clean SQL from a model's response.

When the model is asked to reason before writing SQL (which produces better
queries), its raw output can contain that reasoning, markdown code fences, or
explanatory prose around the actual query. This module pulls out just the SQL
so the rest of the pipeline always works with a clean statement.

It is deliberately conservative: it looks for the SQL by recognised starting
keywords and strips the obvious wrappers, but never rewrites the query itself.
"""

from __future__ import annotations

import re

# A query we care about starts with one of these (read-only or a refusal).
_SQL_START = re.compile(r"(?is)\b(WITH|SELECT)\b")


def extract_sql(text: str) -> str:
    """
    Return the SQL portion of a model response.

    Handles three common shapes:
      1. A ```sql ... ``` fenced block -> take its contents.
      2. Reasoning text followed by the query -> take from the first SELECT/WITH.
      3. A refusal comment starting with -- -> return it unchanged.
    Falls back to the trimmed original if nothing matches.
    """
    if not text:
        return ""

    s = text.strip()

    # A refusal comment is meaningful on its own - keep it as-is.
    if s.startswith("--"):
        return s

    # 1. Prefer the contents of a fenced code block if present.
    fence = re.search(r"```(?:sql)?\s*(.+?)```", s, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        s = fence.group(1).strip()

    # 2. Drop any leading prose before the first SELECT/WITH.
    match = _SQL_START.search(s)
    if match:
        s = s[match.start():].strip()

    # 3. If the query is followed by trailing prose after a final semicolon,
    #    cut at the first statement terminator to keep a single statement.
    semi = s.find(";")
    if semi != -1:
        s = s[: semi + 1]

    return s.strip()
