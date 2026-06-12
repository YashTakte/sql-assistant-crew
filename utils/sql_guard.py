"""
SQL safety guard.

The agents are *instructed* to produce read-only SELECT queries, but an LLM can
ignore instructions. This module is a deterministic, non-LLM backstop that
inspects the final SQL before it ever touches the database and rejects anything
that could modify data or run multiple statements. Defense in depth.
"""

import sqlparse

# Statement keywords that must never reach the database from a query assistant.
_FORBIDDEN_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "REPLACE", "GRANT", "REVOKE", "ATTACH", "DETACH",
    "PRAGMA", "VACUUM", "REINDEX",
}


class UnsafeQueryError(Exception):
    """Raised when a query is not a safe, single read-only SELECT."""


def is_safe_select(sql: str) -> tuple[bool, str]:
    """
    Validate that `sql` is a single, read-only SELECT statement.

    Returns (True, "") when safe, or (False, reason) when not. This is a
    conservative check: anything ambiguous is rejected.
    """
    if not sql or not sql.strip():
        return False, "Empty query."

    # Reject SQL comments-only responses (the agent's way of saying "can't do it").
    stripped = sql.strip()
    if stripped.startswith("--"):
        return False, "The assistant returned an explanation, not a query."

    # Split into statements so we can reject "SELECT ...; DROP ...;" injection.
    statements = [s for s in sqlparse.parse(sql) if str(s).strip()]
    if len(statements) != 1:
        return False, "Only a single SQL statement is allowed."

    statement = statements[0]

    # The statement type must be SELECT (sqlparse understands CTEs/WITH too).
    stmt_type = statement.get_type()
    if stmt_type != "SELECT":
        return False, f"Only SELECT queries are allowed (got {stmt_type})."

    # Belt-and-suspenders: scan tokens for any forbidden keyword.
    upper_sql = sql.upper()
    for keyword in _FORBIDDEN_KEYWORDS:
        # Word-boundary-ish check to avoid matching column names like "created_at".
        if f"{keyword} " in f"{upper_sql} " or upper_sql.startswith(keyword + " "):
            return False, f"Forbidden keyword detected: {keyword}."

    return True, ""


def assert_safe_select(sql: str) -> None:
    """Raise UnsafeQueryError if `sql` is not a safe SELECT."""
    safe, reason = is_safe_select(sql)
    if not safe:
        raise UnsafeQueryError(reason)
