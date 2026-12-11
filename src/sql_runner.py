"""
Customer Churn Analysis — SQL Runner
Runs .sql files against the SQLite database and returns DataFrames.
"""

import os
import sqlite3
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SQL_DIR = os.path.join(BASE_DIR, "sql")
DB_PATH = os.path.join(BASE_DIR, "data", "churn.db")


def run_query(sql: str, conn: sqlite3.Connection) -> pd.DataFrame:
    """Execute a SQL string and return a DataFrame."""
    return pd.read_sql_query(sql, conn)


def run_sql_file(filename: str, conn: sqlite3.Connection) -> pd.DataFrame:
    """Load and execute a .sql file, return results as DataFrame."""
    path = os.path.join(SQL_DIR, filename)
    with open(path, "r") as f:
        sql = f.read()
    df = run_query(sql, conn)
    print(f"[sql_runner] {filename} → {len(df)} rows")
    return df


def run_all_queries(conn: sqlite3.Connection) -> dict:
    """Run all SQL analysis files and return dict of DataFrames."""
    files = sorted(f for f in os.listdir(SQL_DIR) if f.endswith(".sql"))
    results = {}
    for fname in files:
        key = fname.replace(".sql", "")
        results[key] = run_sql_file(fname, conn)
    return results


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    results = run_all_queries(conn)
    for name, df in results.items():
        print(f"\n{'='*50}\n{name}\n{'='*50}")
        print(df.to_string(index=False))
