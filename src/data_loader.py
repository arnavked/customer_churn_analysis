"""
Customer Churn Analysis — Data Loader
Loads raw CSV, validates schema, and populates a SQLite database.
"""

import os
import sqlite3
import requests
import pandas as pd


RAW_DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
    "/master/data/Telco-Customer-Churn.csv"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "telco_churn.csv")
DB_PATH = os.path.join(BASE_DIR, "data", "churn.db")

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def download_dataset() -> None:
    """Download the Telco churn CSV if not already present."""
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    if os.path.exists(RAW_PATH):
        print(f"[data_loader] Dataset already exists at {RAW_PATH}")
        return
    print("[data_loader] Downloading Telco Customer Churn dataset...")
    try:
        response = requests.get(RAW_DATA_URL, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"[data_loader] Failed to download dataset from {RAW_DATA_URL}: {exc}"
        ) from exc
    with open(RAW_PATH, "wb") as f:
        f.write(response.content)
    print(f"[data_loader] Saved to {RAW_PATH}")


def load_raw() -> pd.DataFrame:
    """Load raw CSV and validate schema."""
    download_dataset()
    df = pd.read_csv(RAW_PATH)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[data_loader] Missing columns: {missing}")
    print(f"[data_loader] Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def load_to_sqlite(df: pd.DataFrame) -> sqlite3.Connection:
    """Load the dataframe into the SQLite database and return its connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    print(f"[data_loader] Loaded {len(df):,} rows into SQLite → {DB_PATH}")
    return conn


if __name__ == "__main__":
    raw = load_raw()
    print(raw.head())
