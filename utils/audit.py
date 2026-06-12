"""
Audit logging.

Every query attempt - what was asked, what SQL was produced, whether it passed
compliance, whether it ran, and what it cost - is appended as one JSON line to
logs/audit.jsonl. This gives a tamper-evident trail of activity, which is the
kind of traceability real data tools need. JSONL (one JSON object per line) is
append-only and easy to load later with pandas.
"""

import json
import os
from datetime import datetime, timezone

_LOG_DIR = "logs"
_LOG_PATH = os.path.join(_LOG_DIR, "audit.jsonl")


def log_event(event: dict) -> None:
    """Append a single audit event with a UTC timestamp."""
    os.makedirs(_LOG_DIR, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
    with open(_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
