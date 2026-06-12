"""
Query cache.

Generating SQL for the same question against the same schema produces the same
result every time, so calling the LLM again is wasted time and money. This cache
stores the generated SQL keyed by a hash of (question + schema + model). On a
repeat question we return the stored SQL instantly with zero LLM calls.

Design:
  * Persistent (JSON file on disk) so it survives restarts.
  * Model-aware: switching models or editing the schema produces a different
    key, so you never get a stale answer from a different setup.
  * Tiny and dependency-free: a single JSON file, easy to inspect or delete.
"""

import hashlib
import json
import os
import threading
from datetime import datetime, timezone

_CACHE_DIR = "data"
_CACHE_PATH = os.path.join(_CACHE_DIR, "query_cache.json")

# A lock so concurrent Streamlit reruns don't corrupt the file.
_lock = threading.Lock()


def _make_key(question: str, schema: str, model: str) -> str:
    """Build a stable hash key from the inputs that affect the output."""
    # Normalize the question so trivial differences (case, surrounding spaces)
    # still hit the cache.
    normalized = question.strip().lower()
    raw = f"{normalized}||{schema}||{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load() -> dict:
    """Read the cache file, returning an empty dict if it doesn't exist."""
    if not os.path.exists(_CACHE_PATH):
        return {}
    try:
        with open(_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        # A corrupt cache should never break the app - start fresh.
        return {}


def _save(cache: dict) -> None:
    """Write the cache file."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def get_cached_sql(question: str, schema: str, model: str) -> str | None:
    """Return previously generated SQL for this exact input, or None."""
    key = _make_key(question, schema, model)
    with _lock:
        cache = _load()
        entry = cache.get(key)
    return entry["sql"] if entry else None


def set_cached_sql(question: str, schema: str, model: str, sql: str) -> None:
    """Store generated SQL so the same question is free next time."""
    key = _make_key(question, schema, model)
    with _lock:
        cache = _load()
        cache[key] = {
            "question": question.strip(),
            "model": model,
            "sql": sql,
            "cached_at": datetime.now(timezone.utc).isoformat(),
        }
        _save(cache)


def clear_cache() -> int:
    """Delete all cached entries. Returns how many were removed."""
    with _lock:
        cache = _load()
        n = len(cache)
        _save({})
    return n
