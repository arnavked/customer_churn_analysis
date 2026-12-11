"""
Customer Churn Analysis — ML Model
Logistic Regression pipeline + SHAP explainability + Risk Tier assignment.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR    = os.path.join(BASE_DIR, "reports", "figures")
PRED_PATH  = os.path.join(BASE_DIR, "data", "processed", "churn_predictions.csv")


# ── Risk Tier Assignment ──────────────────────────────────────────────────────
def assign_risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    elif prob >= 0.50:
        return "HIGH"
    elif prob >= 0.25:
        return "MEDIUM"
    else:
        return "LOW"


# ── Build & Train Pipeline ────────────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # handles imbalanced churn labels
            random_state=42,
            C=0.5,
        )),
    ])


def train_model(X: pd.DataFrame, y: pd.Series):
    """
    Train logistic regression with cross-validation.
    Returns (pipeline, metrics_dict).
    """
    pipe = build_pipeline()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_roc  = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    cv_acc  = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    cv_f1   = cross_val_score(pipe, X, y, cv=cv, scoring="f1")

    pipe.fit(X, y)

    y_pred  = pipe.predict(X)
    y_proba = pipe.predict_proba(X)[:, 1]

    metrics = {
        "cv_roc_auc_mean":  cv_roc.mean(),
        "cv_roc_auc_std":   cv_roc.std(),
        "cv_accuracy_mean": cv_acc.mean(),
        "cv_f1_mean":       cv_f1.mean(),
        "train_accuracy":   accuracy_score(y, y_pred),
        "train_roc_auc":    roc_auc_score(y, y_proba),
        "classification_report": classification_report(y, y_pred),
    }

    print("\n" + "="*55)
    print("  MODEL PERFORMANCE SUMMARY")
    print("="*55)
    print(f"  CV ROC-AUC : {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f}")
    print(f"  CV Accuracy: {metrics['cv_accuracy_mean']:.4f}")
    print(f"  CV F1-Score: {metrics['cv_f1_mean']:.4f}")
    print("="*55)
    print(metrics["classification_report"])

    return pipe, metrics


# ── SHAP Explainability ───────────────────────────────────────────────────────
def compute_shap(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """
    Compute SHAP values using the linear explainer for logistic regression.
    Returns shap_values array (n_samples × n_features).
    """
    print("[model] Computing SHAP values...")
    clf      = pipe.named_steps["clf"]
    scaler   = pipe.named_steps["scaler"]
    imputer  = pipe.named_steps["imputer"]

    X_imp    = imputer.transform(X)
    X_scaled = scaler.transform(X_imp)

    explainer   = shap.LinearExplainer(clf, X_scaled, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_scaled)
    return shap_values


def plot_shap_summary(shap_values: np.ndarray, X: pd.DataFrame) -> str:
    """Save SHAP beeswarm summary plot."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X,
        show=False,
        plot_size=None,
        max_display=15,
    )
    plt.title("SHAP Feature Importance — Top 15 Churn Drivers",
              fontsize=14, fontweight="bold", pad=15)
    path = os.path.join(FIG_DIR, "08_shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[model] Saved SHAP summary → {path}")
    return path


def plot_confusion_matrix(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> str:
    """Save confusion matrix plot."""
    os.makedirs(FIG_DIR, exist_ok=True)
    y_pred = pipe.predict(X)
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    path = os.path.join(FIG_DIR, "09_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[model] Saved confusion matrix → {path}")
    return path


# ── Build Predictions DataFrame ───────────────────────────────────────────────
def build_predictions(pipe: Pipeline, shap_values: np.ndarray,
                       X: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-customer predictions with:
    CustomerID | ChurnProbability | RiskTier | TopDriver | TopDriverImpact
    """
    proba = pipe.predict_proba(X)[:, 1]

    # Top SHAP driver per customer
    abs_shap   = np.abs(shap_values)
    top_idx    = abs_shap.argmax(axis=1)
    top_driver = X.columns[top_idx]
    top_impact = shap_values[np.arange(len(shap_values)), top_idx]

    pred_df = pd.DataFrame({
        "CustomerID":       raw_df["customerID"].values,
        "ChurnProbability": np.round(proba, 4),
        "RiskTier":         [assign_risk_tier(p) for p in proba],
        "TopDriver":        top_driver,
        "TopDriverImpact":  np.round(top_impact, 4),
        "ActualChurn":      raw_df["Churn"].values,
    })

    pred_df = pred_df.sort_values("ChurnProbability", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(PRED_PATH), exist_ok=True)
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"[model] Predictions saved → {PRED_PATH}")
    print(pred_df["RiskTier"].value_counts().to_string())
    return pred_df


# ── Full Model Pipeline ───────────────────────────────────────────────────────
def run_model(X: pd.DataFrame, y: pd.Series, raw_df: pd.DataFrame):
    """
    Entry point: train, explain, evaluate, export.
    Returns (pipe, metrics, pred_df, shap_values).
    """
    pipe, metrics = train_model(X, y)

    shap_values = compute_shap(pipe, X)
    plot_shap_summary(shap_values, X)
    plot_confusion_matrix(pipe, X, y)

    pred_df = build_predictions(pipe, shap_values, X, raw_df)

    # Save model
    model_path = os.path.join(MODELS_DIR, "churn_model.pkl")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipe, model_path)
    print(f"[model] Model saved → {model_path}")

    return pipe, metrics, pred_df, shap_values
