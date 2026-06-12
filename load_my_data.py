"""
Load your own data into the assistant.

Turns a CSV or Excel file into a SQLite database that the assistant can query.
This is the simplest way to point the tool at YOUR data instead of the bundled
sample.

Usage:
    python load_my_data.py path/to/your_file.csv
    python load_my_data.py path/to/your_file.xlsx --table sales

After loading, rebuild the schema index so retrieval knows about your tables:
    python build_index.py

Then run the app as usual:
    streamlit run app.py

Notes:
    * A CSV becomes a single table (named after the file, or --table).
    * An Excel file becomes one table per sheet (each sheet name is a table).
    * Column names are taken from the header row of your file.
    * The target database path comes from DB_PATH in your .env
      (defaults to data/sample_db.sqlite, so consider setting a new path
       like DB_PATH=data/my_data.sqlite to avoid overwriting the sample).
"""

import argparse
import os
import sqlite3
import sys

import pandas as pd

from config.settings import settings


def _clean_table_name(name: str) -> str:
    """Make a safe SQL table name from a filename or sheet name."""
    base = os.path.splitext(os.path.basename(name))[0]
    safe = "".join(ch if ch.isalnum() else "_" for ch in base).strip("_")
    return safe.lower() or "data"


def load_file(path: str, table: str | None) -> None:
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    db_path = settings.db_path
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)

    ext = os.path.splitext(path)[1].lower()

    if ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        table_name = table or _clean_table_name(path)
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"Loaded {len(df)} rows into table '{table_name}'.")

    elif ext in (".xlsx", ".xls"):
        # One table per sheet.
        sheets = pd.read_excel(path, sheet_name=None)
        for sheet_name, df in sheets.items():
            table_name = table or _clean_table_name(sheet_name)
            df.to_sql(table_name, conn, if_exists="replace", index=False)
            print(f"Loaded {len(df)} rows into table '{table_name}'.")

    else:
        print(f"Unsupported file type: {ext}. Use .csv, .tsv, .xlsx, or .xls.")
        conn.close()
        sys.exit(1)

    conn.close()
    print(f"\nDatabase written to {db_path}")
    print("Next steps:")
    print("  python build_index.py     # update the schema index")
    print("  streamlit run app.py      # start the assistant")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load CSV/Excel into SQLite.")
    parser.add_argument("file", help="Path to your .csv, .tsv, .xlsx, or .xls file")
    parser.add_argument(
        "--table",
        default=None,
        help="Optional table name (CSV only; Excel uses sheet names).",
    )
    args = parser.parse_args()
    load_file(args.file, args.table)
