"""
Customer Churn Analysis — ML Model
Preprocessing, Logistic Regression, held-out evaluation, SHAP, and scoring.
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .data_loader import normalize_raw_data, validate_raw_data
    from .preprocessing import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        clean_and_engineer,
        get_feature_matrix,
    )
except ImportError:
    from data_loader import normalize_raw_data, validate_raw_data
    from preprocessing import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        clean_and_engineer,
        get_feature_matrix,
    )

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
PRED_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_predictions.csv")
OOF_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_oof_predictions.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_test_predictions.csv")
DECISION_THRESHOLD = 0.5


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


def build_pipeline() -> Pipeline:
    """Build a model that learns imputation, scaling, and encoding during fit."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
            C=0.5,
        )),
    ])


def _score_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def train_model(X: pd.DataFrame, y: pd.Series):
    """
    Evaluate with 5-fold CV and out-of-fold predictions on the training split,
    score a held-out test split, then fit the returned scoring model on all rows.

    Returns (final_pipeline, metrics, oof_predictions, test_predictions).
    """
    if y is None or y.nunique() != 2:
        raise ValueError("Training requires a binary target with both classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    cv_results = cross_validate(
        build_pipeline(),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )
    oof_probabilities = cross_val_predict(
        build_pipeline(),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_labels = (oof_probabilities >= DECISION_THRESHOLD).astype(int)
    oof_predictions = pd.DataFrame({
        "ActualChurn": y_train.map({0: "No", 1: "Yes"}),
        "ChurnProbability": np.round(oof_probabilities, 4),
        "PredictedChurn": np.where(oof_labels == 1, "Yes", "No"),
    }, index=y_train.index)

    evaluation_pipeline = build_pipeline()
    evaluation_pipeline.fit(X_train, y_train)
    test_probabilities = evaluation_pipeline.predict_proba(X_test)[:, 1]
    test_labels = (test_probabilities >= DECISION_THRESHOLD).astype(int)
    test_predictions = pd.DataFrame({
        "ActualChurn": y_test.map({0: "No", 1: "Yes"}),
        "ChurnProbability": np.round(test_probabilities, 4),
        "PredictedChurn": np.where(test_labels == 1, "Yes", "No"),
    }, index=y_test.index)

    metrics = {
        **{
            f"cv_{name}_mean": float(np.mean(cv_results[f"test_{name}"]))
            for name in scoring
        },
        **{
            f"cv_{name}_std": float(np.std(cv_results[f"test_{name}"]))
            for name in scoring
        },
        **{
            f"test_{name}": value
            for name, value in _score_metrics(y_test, test_labels, test_probabilities).items()
        },
        "test_confusion_matrix": confusion_matrix(y_test, test_labels).tolist(),
        "test_classification_report": classification_report(
            y_test,
            test_labels,
            target_names=["Stayed", "Churned"],
            zero_division=0,
        ),
        "decision_threshold": DECISION_THRESHOLD,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    print("\n" + "=" * 60)
    print("  5-FOLD CV ON TRAINING SPLIT")
    print("=" * 60)
    for name in scoring:
        print(f"  {name.upper():10s}: {metrics[f'cv_{name}_mean']:.4f} ± {metrics[f'cv_{name}_std']:.4f}")
    print("\n  HELD-OUT TEST SPLIT")
    print("=" * 60)
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"  {name.upper():10s}: {metrics[f'test_{name}']:.4f}")
    print(f"  Decision threshold: {DECISION_THRESHOLD:.2f}")
    print(metrics["test_classification_report"])

    final_pipeline = build_pipeline()
    final_pipeline.fit(X, y)
    return final_pipeline, metrics, oof_predictions, test_predictions


def transform_features(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Return the fitted pipeline's transformed features with stable names."""
    preprocessor = pipe.named_steps["preprocessor"]
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return pd.DataFrame(
        transformed,
        index=X.index,
        columns=preprocessor.get_feature_names_out(),
    )


def compute_shap(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Compute Linear SHAP values on the fitted, transformed feature matrix."""
    transformed = transform_features(pipe, X).to_numpy()
    clf = pipe.named_steps["clf"]
    explainer = shap.LinearExplainer(
        clf,
        transformed,
        feature_perturbation="interventional",
    )
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    return np.asarray(values)


def plot_shap_summary(shap_values: np.ndarray, transformed_X: pd.DataFrame) -> str:
    """Save the SHAP summary plot using the model's actual encoded inputs."""
    os.makedirs(FIG_DIR, exist_ok=True)
    shap.summary_plot(
        shap_values,
        transformed_X,
        show=False,
        plot_size=None,
        max_display=15,
    )
    plt.title(
        "SHAP Feature Importance - Top 15 Churn Drivers",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    path = os.path.join(FIG_DIR, "08_shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[model] Saved SHAP summary → {path}")
    return path


def plot_confusion_matrix(matrix) -> str:
    """Save the held-out test confusion matrix."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(matrix),
        display_labels=["Stayed", "Churned"],
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Held-Out Test Confusion Matrix", fontsize=14, fontweight="bold")
    path = os.path.join(FIG_DIR, "09_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[model] Saved held-out confusion matrix → {path}")
    return path


def _build_prediction_frame(
    pipe: Pipeline,
    transformed_X: pd.DataFrame,
    shap_values: np.ndarray,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    probabilities = pipe.predict_proba(
        raw_df_to_features(raw_df)
    )[:, 1]
    abs_shap = np.abs(shap_values)
    top_indices = abs_shap.argmax(axis=1)
    top_drivers = transformed_X.columns.to_numpy()[top_indices]
    top_impacts = shap_values[np.arange(len(shap_values)), top_indices]
    return pd.DataFrame({
        "CustomerID": raw_df["customerID"].to_numpy(),
        "ChurnProbability": np.round(probabilities, 4),
        "RiskTier": [assign_risk_tier(p) for p in probabilities],
        "TopDriver": top_drivers,
        "TopDriverImpact": np.round(top_impacts, 4),
    })


def raw_df_to_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and transform raw records into the model's input columns."""
    raw_df = normalize_raw_data(raw_df)
    validate_raw_data(raw_df, require_target=False)
    engineered = clean_and_engineer(raw_df)
    X, _ = get_feature_matrix(engineered)
    return X


def score_customers(pipe: Pipeline, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Score raw customer records without requiring or exporting churn labels."""
    raw_df = normalize_raw_data(raw_df)
    X = raw_df_to_features(raw_df)
    transformed_X = transform_features(pipe, X)
    shap_values = compute_shap(pipe, X)
    return _build_prediction_frame(pipe, transformed_X, shap_values, raw_df)


def _evaluation_export(raw_df: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    export = evaluation.copy()
    export.insert(0, "CustomerID", raw_df.loc[export.index, "customerID"].to_numpy())
    return export.reset_index(drop=True)


def run_model(X: pd.DataFrame, y: pd.Series, raw_df: pd.DataFrame):
    """
    Train, evaluate on CV/held-out rows, explain and score customer records.
    Returns (pipeline, metrics, scoring_predictions, shap_values).
    """
    pipe, metrics, oof_predictions, test_predictions = train_model(X, y)

    for path, predictions in [(OOF_PATH, oof_predictions), (TEST_PATH, test_predictions)]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _evaluation_export(raw_df, predictions).to_csv(path, index=False)
        print(f"[model] Evaluation predictions saved → {path}")

    plot_confusion_matrix(metrics["test_confusion_matrix"])

    transformed_X = transform_features(pipe, X)
    shap_values = compute_shap(pipe, X)
    plot_shap_summary(shap_values, transformed_X)

    pred_df = _build_prediction_frame(pipe, transformed_X, shap_values, raw_df)
    os.makedirs(os.path.dirname(PRED_PATH), exist_ok=True)
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"[model] Scoring output saved → {PRED_PATH}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "churn_model.pkl")
    joblib.dump(pipe, model_path)
    print(f"[model] Model saved → {model_path}")

    return pipe, metrics, pred_df, shap_values
