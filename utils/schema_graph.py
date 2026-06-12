"""
Schema graph: deterministic knowledge of how tables connect.

The SQL generator's biggest weakness is figuring out how to join tables. Rather
than hoping the model infers join paths from a flat column list, we compute them
ourselves. SQLite already records every foreign key, so we build a graph of the
tables and find the shortest join path between any two with a breadth-first
search. The model is then handed the exact path and only has to write the SELECT
logic.

This module knows nothing about LLMs. It is pure, testable database knowledge.
"""

from __future__ import annotations

import sqlite3
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ForeignKey:
    """One foreign-key edge: from_table.from_col references to_table.to_col."""
    from_table: str
    from_col: str
    to_table: str
    to_col: str


@dataclass(frozen=True)
class JoinStep:
    """A single hop in a join path, ready to render as a JOIN clause."""
    left_table: str
    left_col: str
    right_table: str
    right_col: str

    def as_clause(self) -> str:
        """Render as a readable ON condition."""
        return (f"{self.right_table} ON "
                f"{self.left_table}.{self.left_col} = "
                f"{self.right_table}.{self.right_col}")


class SchemaGraph:
    """Builds a graph of tables linked by foreign keys and finds join paths."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._tables: list[str] = []
        self._columns: dict[str, list[str]] = {}
        self._fks: list[ForeignKey] = []
        # adjacency: table -> list of (neighbor_table, JoinStep)
        self._adj: dict[str, list[tuple[str, JoinStep]]] = {}
        self._build()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        self._tables = [row[0] for row in cur.fetchall()]

        for table in self._tables:
            cur.execute(f"PRAGMA table_info({table})")
            self._columns[table] = [row[1] for row in cur.fetchall()]
            self._adj.setdefault(table, [])

        for table in self._tables:
            cur.execute(f"PRAGMA foreign_key_list({table})")
            for fk in cur.fetchall():
                # PRAGMA columns: id, seq, table, from, to, on_update, ...
                ref_table, from_col, to_col = fk[2], fk[3], fk[4]
                edge = ForeignKey(table, from_col, ref_table, to_col)
                self._fks.append(edge)

                # The graph is undirected for pathfinding: you can join either
                # direction. Store a JoinStep oriented for each direction.
                self._adj[table].append((
                    ref_table,
                    JoinStep(table, from_col, ref_table, to_col),
                ))
                self._adj.setdefault(ref_table, []).append((
                    table,
                    JoinStep(ref_table, to_col, table, from_col),
                ))

        conn.close()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def tables(self) -> list[str]:
        return list(self._tables)

    def columns_of(self, table: str) -> list[str]:
        return list(self._columns.get(table, []))

    def relationships(self) -> list[str]:
        """Human-readable list of every foreign-key link."""
        return [
            f"{fk.from_table}.{fk.from_col} links to {fk.to_table}.{fk.to_col}"
            for fk in self._fks
        ]

    def join_path(self, start: str, goal: str) -> list[JoinStep] | None:
        """
        Shortest sequence of joins connecting `start` to `goal`, or None if the
        tables aren't connected. Uses BFS so the path has the fewest hops.
        """
        if start == goal:
            return []
        if start not in self._adj or goal not in self._adj:
            return None

        # BFS, tracking the JoinStep used to reach each table.
        visited = {start}
        queue: deque[tuple[str, list[JoinStep]]] = deque([(start, [])])
        while queue:
            table, path = queue.popleft()
            for neighbor, step in self._adj[table]:
                if neighbor in visited:
                    continue
                new_path = path + [step]
                if neighbor == goal:
                    return new_path
                visited.add(neighbor)
                queue.append((neighbor, new_path))
        return None

    def join_paths_among(self, tables: list[str]) -> list[str]:
        """
        For a set of relevant tables, return readable join hints connecting them.

        We anchor on the first table and find a path to each of the others, then
        deduplicate the individual hops. This gives the model the concrete joins
        it needs without it having to search the schema itself.
        """
        hints, _ = self.join_plan(tables)
        return hints

    def join_plan(self, tables: list[str]) -> tuple[list[str], set[str]]:
        """
        Return (join hints, all tables involved) for a set of relevant tables.

        Crucially, the second value includes any *bridge* tables the join paths
        pass through, even if they weren't in the input list. The caller must
        make sure every table in this set is described in the schema it sends to
        the model, otherwise the model is told to join a table it cannot see.
        """
        tables = [t for t in tables if t in self._adj]
        involved: set[str] = set(tables)
        if len(tables) < 2:
            return [], involved

        anchor = tables[0]
        seen: set[str] = set()
        hints: list[str] = []
        for other in tables[1:]:
            path = self.join_path(anchor, other)
            if not path:
                continue
            for step in path:
                # Every table touched by the path must end up in the schema.
                involved.add(step.left_table)
                involved.add(step.right_table)
                clause = step.as_clause()
                if clause not in seen:
                    seen.add(clause)
                    hints.append(f"JOIN {clause}")
        return hints, involved

    def table_schema(self, table: str) -> str:
        """A one-line schema description for a single table."""
        cols = ", ".join(self.columns_of(table))
        return f"- {table}: {cols}"
