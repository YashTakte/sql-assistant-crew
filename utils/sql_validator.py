"""
SQL validator: catch broken queries before they run.

The generator can produce SQL that references a wrong column, mistypes a table,
or has a syntax error. Rather than discovering that only when we try to execute
it (or worse, returning a confusing result), we dry-run the query first. SQLite's
EXPLAIN compiles a query without running it, so it surfaces errors cheaply and
without touching any data.

If validation fails, the caller can feed the exact error back to the model for
one correction pass. This module knows nothing about LLMs.
"""

from __future__ import annotations

import sqlite3


def validate_sql(sql: str, db_path: str) -> tuple[bool, str]:
    """
    Dry-run `sql` with EXPLAIN to check it compiles against the schema.

    Returns (True, "") if the query is valid, or (False, error_message) with the
    database's own error text (e.g. "no such column: foo") so it can guide a fix.
    Nothing is executed and no data is read.
    """
    if not sql or not sql.strip():
        return False, "The query is empty."

    # Open read-only so validation can never modify anything.
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        # EXPLAIN compiles the statement and reports schema/syntax errors,
        # but does not run it or return rows.
        conn.execute(f"EXPLAIN {sql}")
        return True, ""
    except sqlite3.Error as e:
        return False, str(e)
    finally:
        conn.close()
