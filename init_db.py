"""
One-time database setup script.

Run this once before starting the app to create and populate the sample
SQLite database:

    python init_db.py
"""

from config.settings import settings
from utils.db_simulator import setup_sample_db


if __name__ == "__main__":
    setup_sample_db(settings.db_path)
    print(f" Sample database created at {settings.db_path}")
