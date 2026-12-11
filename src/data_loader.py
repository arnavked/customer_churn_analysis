"""
Customer Churn Analysis — Data Loader
Loads raw CSV, validates schema, and populates a SQLite database.
"""

import os
import sqlite3
import requests
import numpy as np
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

REQUIRED_FEATURE_COLUMNS = [c for c in REQUIRED_COLUMNS if c != "Churn"]

CATEGORICAL_VALUES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    },
}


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
    df = normalize_raw_data(pd.read_csv(RAW_PATH))
    validate_raw_data(df)
    print(f"[data_loader] Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def normalize_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Trim surrounding whitespace from string fields without mutating input."""
    normalized = df.copy()
    for column in normalized.select_dtypes(include=["object", "string"]).columns:
        normalized[column] = normalized[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    return normalized


def validate_raw_data(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate the Telco schema and basic value constraints.

    Blank TotalCharges values are allowed because the preprocessing step imputes
    them. A churn label is optional only when preparing records for scoring.
    """
    required = REQUIRED_COLUMNS if require_target else REQUIRED_FEATURE_COLUMNS
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"[data_loader] Missing required columns: {missing}")
    if df.empty:
        raise ValueError("[data_loader] Dataset contains no rows")

    issues = []
    customer_ids = df["customerID"].astype("string").str.strip()
    if customer_ids.isna().any() or customer_ids.eq("").any():
        issues.append("customerID contains missing or blank values")
    if customer_ids.duplicated().any():
        issues.append("customerID contains duplicate values")

    if "Churn" in df.columns:
        churn_values = df["Churn"].dropna().astype("string").str.strip()
        invalid_churn = sorted(set(churn_values.unique()) - {"Yes", "No"})
        if invalid_churn:
            issues.append(f"Churn has unsupported values: {invalid_churn}")
        if df["Churn"].isna().any():
            issues.append("Churn contains missing values")

    for column, allowed in CATEGORICAL_VALUES.items():
        if column not in df.columns:
            continue
        values = df[column].dropna().astype("string").str.strip()
        invalid = sorted(set(values.unique()) - allowed)
        if invalid:
            issues.append(f"{column} has unsupported values: {invalid}")

    for column in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        if column not in df.columns:
            continue
        original = df[column]
        stripped = original.astype("string").str.strip()
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & stripped.ne("") & numeric.isna()
        if invalid.any():
            issues.append(f"{column} contains non-numeric values")
            continue
        if column != "TotalCharges" and numeric.isna().any():
            issues.append(f"{column} contains missing values")
        non_null = numeric.dropna()
        if not np.isfinite(non_null.to_numpy(dtype=float)).all():
            issues.append(f"{column} contains non-finite values")
        elif column in {"MonthlyCharges", "TotalCharges"} and non_null.lt(0).any():
            issues.append(f"{column} contains negative values")
        elif column == "tenure" and ((non_null.lt(0) | non_null.gt(72) | (non_null % 1 != 0)).any()):
            issues.append("tenure must contain whole months from 0 through 72")
        elif column == "SeniorCitizen" and not set(non_null.unique()).issubset({0, 1}):
            issues.append("SeniorCitizen must contain only 0 or 1")

    if issues:
        raise ValueError("[data_loader] Invalid dataset: " + "; ".join(issues))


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
