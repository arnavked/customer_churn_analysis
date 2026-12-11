"""
Customer Churn Analysis — Preprocessing
Feature engineering, cleaning, and encoding pipeline.
"""

import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_clean.csv")

NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "charge_ratio", "service_count",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_group",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline.
    Returns a clean DataFrame ready for EDA and modelling.
    """
    df = df.copy()

    # ── 1. Fix TotalCharges (blank strings → NaN → fill with monthly × tenure)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    mask = df["TotalCharges"].isna()
    df.loc[mask, "TotalCharges"] = (
        df.loc[mask, "MonthlyCharges"] * df.loc[mask, "tenure"]
    )

    # ── 2. Binary target (omitted for unlabeled scoring records)
    if "Churn" in df.columns:
        df["Churn_Binary"] = (df["Churn"] == "Yes").astype(int)

    # ── 3. Tenure group (human-readable)
    bins   = [-1, 6, 12, 24, 48, np.inf]
    labels = ["0-6 mo (New)", "7-12 mo (Growing)",
              "13-24 mo (Maturing)", "25-48 mo (Established)", "49+ mo (Loyal)"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels)

    # ── 4. Charge ratio: monthly spend as fraction of lifetime spend
    df["charge_ratio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / df["TotalCharges"],
        0.0,
    )

    # ── 5. Service count: active base service and add-on fields (9 fields total)
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["service_count"] = df[service_cols].apply(
        lambda row: sum(v not in ["No", "No internet service",
                                   "No phone service"] for v in row),
        axis=1,
    )

    print(f"[preprocessing] Shape after engineering: {df.shape}")
    return df


def get_feature_matrix(df: pd.DataFrame):
    """Return raw model features and an optional binary target."""
    missing = [column for column in MODEL_FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered model features: {missing}")
    X = df[MODEL_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].astype(object)
    y = df["Churn_Binary"] if "Churn_Binary" in df.columns else None
    return X, y


def save_processed(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"[preprocessing] Saved processed data → {PROCESSED_PATH}")


if __name__ == "__main__":
    from data_loader import load_raw
    raw = load_raw()
    clean = clean_and_engineer(raw)
    save_processed(clean)
    print(clean.dtypes)
