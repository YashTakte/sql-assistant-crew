"""
SQLite database helper.

Creates a sample database for the demo, introspects its schema (so the schema
can be fed to the LLM as context), and runs read-only queries. Query execution
goes through the SQL guard so nothing destructive can run, even if it somehow
slipped past the agents.
"""

import sqlite3

import pandas as pd

from utils.sql_guard import assert_safe_select, UnsafeQueryError


def setup_sample_db(db_path: str) -> None:
    """Create and populate a small sample e-commerce database (idempotent)."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Drop existing tables so the script can be re-run cleanly in development.
    for table in ["order_items", "orders", "products",
                  "customers", "employees", "departments"]:
        cursor.execute(f"DROP TABLE IF EXISTS {table};")

    # --- Schema ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE products (
            product_id   INTEGER PRIMARY KEY,
            product_name TEXT,
            category     TEXT,
            price        REAL
        );
    """)
    cursor.execute("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name        TEXT,
            email       TEXT,
            country     TEXT,
            signup_date TEXT
        );
    """)
    cursor.execute("""
        CREATE TABLE orders (
            order_id     INTEGER PRIMARY KEY,
            customer_id  INTEGER,
            order_date   TEXT,
            total_amount REAL,
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
        );
    """)
    cursor.execute("""
        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id      INTEGER,
            product_id    INTEGER,
            quantity      INTEGER,
            price         REAL,
            FOREIGN KEY(order_id)   REFERENCES orders(order_id),
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );
    """)
    cursor.execute("""
        CREATE TABLE employees (
            employee_id   INTEGER PRIMARY KEY,
            name          TEXT,
            department_id INTEGER,
            hire_date     TEXT
        );
    """)
    cursor.execute("""
        CREATE TABLE departments (
            department_id   INTEGER PRIMARY KEY,
            department_name TEXT
        );
    """)

    # --- Mock data ------------------------------------------------------
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?);", [
        (1, "Widget A", "Widgets", 25.0),
        (2, "Widget B", "Widgets", 30.0),
        (3, "Gadget X", "Gadgets", 45.0),
        (4, "Gadget Y", "Gadgets", 50.0),
        (5, "Thingamajig", "Tools", 15.0),
    ])
    cursor.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?);", [
        (1, "Alice", "alice@example.com", "USA", "2023-10-01"),
        (2, "Bob", "bob@example.com", "Canada", "2023-11-15"),
        (3, "Charlie", "charlie@example.com", "USA", "2024-01-10"),
        (4, "Diana", "diana@example.com", "UK", "2024-02-20"),
    ])
    cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?);", [
        (1, 1, "2024-04-03", 100.0),
        (2, 2, "2024-04-12", 150.0),
        (3, 1, "2024-04-15", 120.0),
        (4, 3, "2024-04-20", 180.0),
        (5, 4, "2024-04-28", 170.0),
    ])
    cursor.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?);", [
        (1, 1, 1, 2, 25.0),
        (2, 1, 2, 1, 30.0),
        (3, 2, 3, 2, 45.0),
        (4, 3, 4, 1, 50.0),
        (5, 4, 5, 3, 15.0),
        (6, 5, 1, 1, 25.0),
    ])
    cursor.executemany("INSERT INTO employees VALUES (?, ?, ?, ?);", [
        (1, "Eve", 1, "2022-01-15"),
        (2, "Frank", 2, "2021-07-23"),
        (3, "Grace", 1, "2023-03-10"),
    ])
    cursor.executemany("INSERT INTO departments VALUES (?, ?);", [
        (1, "Sales"),
        (2, "Engineering"),
        (3, "HR"),
    ])

    conn.commit()
    conn.close()


def get_structured_schema(db_path: str) -> str:
    """
    Return a compact, human-readable schema listing tables, their columns, and
    how the tables relate to each other.

    Including the relationships (foreign keys) is important: it tells the model
    that, say, products.category_id links to categories, so it knows how to join
    across tables instead of giving up. This is the context handed to the LLM.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    lines = ["Available tables and columns:"]
    relationships = []
    for (table_name,) in tables:
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1] for row in cursor.fetchall()]
        lines.append(f"- {table_name}: {', '.join(columns)}")

        # Collect foreign-key links so the model can see how to join tables.
        cursor.execute(f"PRAGMA foreign_key_list({table_name})")
        for fk in cursor.fetchall():
            # fk columns: id, seq, table(referenced), from(col), to(col), ...
            ref_table, from_col, to_col = fk[2], fk[3], fk[4]
            relationships.append(
                f"- {table_name}.{from_col} links to {ref_table}.{to_col}"
            )

    if relationships:
        lines.append("")
        lines.append("How the tables relate (use these to join):")
        lines.extend(relationships)

    conn.close()
    return "\n".join(lines)


def get_per_table_schema(db_path: str) -> dict[str, str]:
    """
    Return one rich schema string per table, keyed by table name.

    Includes the CREATE statement, which gives the embedding model plenty of
    signal for retrieval. This is used for INDEXING, not for the final prompt
    (the prompt uses the leaner version below to avoid drowning the model in
    redundant detail).
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    schemas: dict[str, str] = {}
    for (table_name,) in tables:
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1] for row in cursor.fetchall()]

        cursor.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
            (table_name,),
        )
        create_stmt = cursor.fetchone()
        create_sql = create_stmt[0] if create_stmt else ""

        schemas[table_name] = (
            f"Table: {table_name}\n"
            f"Columns: {', '.join(columns)}\n"
            f"{describe_table_purpose(table_name, columns)}\n"
            f"{create_sql};"
        )

    conn.close()
    return schemas


def get_lean_table_lines(db_path: str) -> dict[str, str]:
    """
    Return a compact one-line schema per table: "- name: col1, col2, ...".

    This is what goes into the PROMPT. It is deliberately terse so the model
    sees the columns it needs without wading through CREATE statements and
    foreign-key declarations (the joins are provided separately as plain hints).
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    lines: dict[str, str] = {}
    for (table_name,) in tables:
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1] for row in cursor.fetchall()]
        lines[table_name] = f"- {table_name}: {', '.join(columns)}"

    conn.close()
    return lines


def describe_table_purpose(table_name: str, columns: list[str]) -> str:
    """
    Generate a plain-English purpose hint from a table's columns.

    This matters for retrieval: a question about "revenue" won't match a table
    called order_items unless the indexed text mentions revenue. We infer common
    concepts from column names so semantically related questions find the table.
    The text is only used for embedding, never shown to the user.
    """
    cols = {c.lower() for c in columns}
    hints: list[str] = []

    if {"quantity", "price"} <= cols or {"quantity", "amount"} <= cols:
        hints.append(
            "line items used to compute revenue, total sales, and income as "
            "quantity multiplied by price"
        )
    if "price" in cols and "product" in table_name.lower():
        hints.append("product pricing")
    if "rating" in cols or "comment" in cols:
        hints.append("ratings and reviews and customer feedback")
    if "stock_level" in cols or "stock" in cols:
        hints.append("inventory and stock levels")
    if "salary" in cols:
        hints.append("employee salaries and compensation")
    if {"amount", "method"} <= cols or "paid_date" in cols:
        hints.append("payments and transactions")
    if "email" in cols or "signup_date" in cols:
        hints.append("customer accounts and contact details")
    if "order_date" in cols or "total_amount" in cols:
        hints.append("orders and purchases")
    if "category_name" in cols or table_name.lower() == "categories":
        hints.append("product categories and groupings")
    if "supplier_name" in cols:
        hints.append("suppliers and vendors")

    if not hints:
        return ""
    return "This table relates to: " + "; ".join(hints) + "."


def count_tables(db_path: str) -> int:
    """Return the number of user tables in the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table';")
    n = cursor.fetchone()[0]
    conn.close()
    return n


def run_query(query: str, db_path: str, row_limit: int = 100) -> pd.DataFrame:
    """
    Execute a read-only query and return the result as a DataFrame.

    The query is validated by the SQL guard first; unsafe queries raise
    UnsafeQueryError and never touch the database. Raises on SQL errors so the
    caller can surface a clear message.
    """
    # Hard safety gate - non-SELECT statements never reach the DB.
    assert_safe_select(query)

    # Open the connection read-only via URI so the driver itself blocks writes.
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    return df.head(row_limit)
