"""
Customer churn model comparison, calibrated evaluation, error analysis, and scoring.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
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
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
PRED_PATH = os.path.join(PROCESSED_DIR, "churn_predictions.csv")
OOF_PATH = os.path.join(PROCESSED_DIR, "churn_oof_predictions.csv")
TEST_PATH = os.path.join(PROCESSED_DIR, "churn_test_predictions.csv")
ERROR_PATH = os.path.join(PROCESSED_DIR, "churn_test_errors.csv")
MODEL_COMPARISON_PATH = os.path.join(MODELS_DIR, "model_comparison.csv")
CHARGE_RATIO_PATH = os.path.join(MODELS_DIR, "charge_ratio_ablation.csv")
METRICS_PATH = os.path.join(MODELS_DIR, "model_evaluation.json")
CALIBRATION_FIG_PATH = os.path.join(FIG_DIR, "10_calibration_curve.png")
DECISION_THRESHOLD = 0.5
DEFAULT_FALSE_NEGATIVE_COST = 1.0
DEFAULT_FALSE_POSITIVE_COST = 1.0

MODEL_CANDIDATES = [
    {"model_name": "Logistic Regression", "class_weight": "balanced"},
    {"model_name": "Logistic Regression", "class_weight": None},
    {"model_name": "Random Forest", "class_weight": "balanced_subsample"},
    {"model_name": "Random Forest", "class_weight": None},
]


def assign_risk_tier(prob: float, thresholds: dict | None = None) -> str:
    """Use learned OOF probability quantiles when available; retain legacy defaults."""
    cuts = thresholds or {"medium": 0.25, "high": 0.50, "critical": 0.75}
    if prob >= cuts["critical"]:
        return "CRITICAL"
    if prob >= cuts["high"]:
        return "HIGH"
    if prob >= cuts["medium"]:
        return "MEDIUM"
    return "LOW"


def build_pipeline(
    model_name: str = "Logistic Regression",
    class_weight: str | None = "balanced",
    include_charge_ratio: bool = True,
) -> Pipeline:
    """Build a full preprocessing/model pipeline for a candidate configuration."""
    numeric_features = [
        feature for feature in NUMERIC_FEATURES
        if include_charge_ratio or feature != "charge_ratio"
    ]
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
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    if model_name == "Logistic Regression":
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=42,
            C=0.5,
        )
    elif model_name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=160,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("clf", classifier),
    ])


def _new_calibrated_model(estimator: Pipeline, cv: int = 5) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=cv,
        ensemble=False,
    )


def _score_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def choose_cost_threshold(
    y_true,
    probabilities,
    false_negative_cost: float = DEFAULT_FALSE_NEGATIVE_COST,
    false_positive_cost: float = DEFAULT_FALSE_POSITIVE_COST,
) -> tuple[float, float]:
    """Minimize empirical weighted error cost on cross-validated training predictions."""
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("Error costs must be non-negative.")
    if false_negative_cost + false_positive_cost == 0:
        raise ValueError("At least one error cost must be greater than zero.")
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(y_true, dtype=int)
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    ranked = []
    for threshold in candidates:
        predicted = probabilities >= threshold
        false_negatives = np.sum((labels == 1) & ~predicted)
        false_positives = np.sum((labels == 0) & predicted)
        cost = (
            false_negatives * false_negative_cost
            + false_positives * false_positive_cost
        )
        ranked.append((float(cost), abs(float(threshold) - 0.5), float(threshold)))
    cost, _, threshold = min(ranked)
    return threshold, cost


def _threshold_cost_table(y_true, probabilities) -> list[dict]:
    rows = []
    for fn_cost, fp_cost in [(1.0, 1.0), (2.0, 1.0), (5.0, 1.0), (10.0, 1.0)]:
        threshold, total_cost = choose_cost_threshold(
            y_true, probabilities, fn_cost, fp_cost
        )
        rows.append({
            "false_negative_cost_units": fn_cost,
            "false_positive_cost_units": fp_cost,
            "decision_threshold": threshold,
            "oof_total_cost_units": total_cost,
        })
    return rows


def _base_estimator(model):
    """Unwrap CalibratedClassifierCV to access its fitted preprocessing pipeline."""
    if hasattr(model, "named_steps"):
        return model
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if calibrated:
        fitted = getattr(calibrated[0], "estimator", None)
        if fitted is not None:
            return fitted
    raise TypeError("Expected a fitted pipeline or calibrated pipeline.")


def _candidate_cv(X, y, cv) -> tuple[list[dict], dict]:
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    rows = []
    for candidate in MODEL_CANDIDATES:
        estimator = build_pipeline(**candidate)
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
        )
        row = {**candidate}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = float(np.mean(values))
            row[f"cv_{metric}_std"] = float(np.std(values))
        rows.append(row)
    rows.sort(
        key=lambda row: (row["cv_pr_auc_mean"], row["cv_roc_auc_mean"]),
        reverse=True,
    )
    return rows, rows[0]


def _plot_calibration(y_true, probabilities, brier) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    observed, predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888", label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", color="#1E376A", label="Held-out model")
    ax.set(
        xlabel="Mean predicted churn probability",
        ylabel="Observed churn fraction",
        title=f"Calibration curve (held-out Brier score {brier:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    path = CALIBRATION_FIG_PATH
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    false_negative_cost: float = DEFAULT_FALSE_NEGATIVE_COST,
    false_positive_cost: float = DEFAULT_FALSE_POSITIVE_COST,
):
    """
    Compare models and class weights on the training partition, calibrate the
    selected candidate, choose a cost threshold from nested OOF predictions,
    and report held-out performance.

    Returns (full_data_scoring_model, metrics, oof_predictions, test_predictions).
    """
    if y is None or y.nunique() != 2:
        raise ValueError("Training requires a binary target with both classes.")
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError("Error costs must be non-negative.")
    if false_negative_cost + false_positive_cost == 0:
        raise ValueError("At least one error cost must be greater than zero.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_rows, selected = _candidate_cv(X_train, y_train, cv)

    selected_base = build_pipeline(
        model_name=selected["model_name"],
        class_weight=selected["class_weight"],
    )
    calibrated_oof = cross_val_predict(
        _new_calibrated_model(selected_base, cv=3),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    decision_threshold, oof_cost = choose_cost_threshold(
        y_train,
        calibrated_oof,
        false_negative_cost,
        false_positive_cost,
    )
    tier_thresholds = {
        "medium": float(np.quantile(calibrated_oof, 0.50)),
        "high": float(np.quantile(calibrated_oof, 0.75)),
        "critical": float(np.quantile(calibrated_oof, 0.90)),
    }

    evaluation_model = _new_calibrated_model(
        build_pipeline(
            model_name=selected["model_name"],
            class_weight=selected["class_weight"],
        ),
        cv=5,
    )
    evaluation_model.fit(X_train, y_train)
    evaluation_model.risk_tier_thresholds_ = tier_thresholds
    test_probabilities = evaluation_model.predict_proba(X_test)[:, 1]
    test_labels = (test_probabilities >= decision_threshold).astype(int)
    test_predictions = pd.DataFrame({
        "ActualChurn": y_test.map({0: "No", 1: "Yes"}),
        "ChurnProbability": np.round(test_probabilities, 8),
        "PredictedChurn": np.where(test_labels == 1, "Yes", "No"),
    }, index=y_test.index)

    oof_labels = (calibrated_oof >= decision_threshold).astype(int)
    oof_predictions = pd.DataFrame({
        "ActualChurn": y_train.map({0: "No", 1: "Yes"}),
        "ChurnProbability": np.round(calibrated_oof, 8),
        "PredictedChurn": np.where(oof_labels == 1, "Yes", "No"),
    }, index=y_train.index)

    oof_metrics = _score_metrics(y_train, oof_labels, calibrated_oof)

    # Ablate charge_ratio on the selected model configuration using the same
    # training-only folds. This tests whether it adds predictive value.
    ablation_rows = []
    for include_charge_ratio in (True, False):
        ablation_model = build_pipeline(
            model_name=selected["model_name"],
            class_weight=selected["class_weight"],
            include_charge_ratio=include_charge_ratio,
        )
        scores = cross_validate(
            ablation_model,
            X_train,
            y_train,
            cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            return_train_score=False,
            n_jobs=1,
        )
        ablation_rows.append({
            "charge_ratio_included": include_charge_ratio,
            "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
            "cv_pr_auc_std": float(np.std(scores["test_pr_auc"])),
            "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(scores["test_roc_auc"])),
        })
    ablation_rows[1]["cv_pr_auc_delta_vs_included"] = (
        ablation_rows[1]["cv_pr_auc_mean"] - ablation_rows[0]["cv_pr_auc_mean"]
    )

    test_metric_values = _score_metrics(y_test, test_labels, test_probabilities)
    metrics = {
        **{
            f"cv_{metric}_mean": selected[f"cv_{metric}_mean"]
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        },
        **{
            f"cv_{metric}_std": selected[f"cv_{metric}_std"]
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        },
        **{f"oof_{metric}": value for metric, value in oof_metrics.items()},
        **{f"test_{metric}": value for metric, value in test_metric_values.items()},
        "test_confusion_matrix": confusion_matrix(y_test, test_labels).tolist(),
        "test_classification_report": classification_report(
            y_test,
            test_labels,
            target_names=["Stayed", "Churned"],
            zero_division=0,
        ),
        "selected_model": selected["model_name"],
        "selected_class_weight": selected["class_weight"] or "none",
        "model_comparison": comparison_rows,
        "charge_ratio_ablation": ablation_rows,
        "threshold_cost_scenarios": _threshold_cost_table(y_train, calibrated_oof),
        "decision_threshold": float(decision_threshold),
        "false_negative_cost": float(false_negative_cost),
        "false_positive_cost": float(false_positive_cost),
        "oof_weighted_error_cost": float(oof_cost),
        "threshold_cost_basis": "OOF predictions from the training partition only",
        "calibration_method": "sigmoid (Platt scaling)",
        "risk_tier_thresholds": tier_thresholds,
        "risk_tier_basis": "training OOF score percentiles: P50, P75, P90",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON (5-FOLD CV ON TRAINING PARTITION)")
    print("=" * 60)
    print(pd.DataFrame(comparison_rows).to_string(index=False))
    print(f"\n  Selected by mean CV PR-AUC: {metrics['selected_model']} "
          f"(class_weight={metrics['selected_class_weight']})")
    print(f"  Calibration: {metrics['calibration_method']}")
    print(f"  Cost-optimized threshold: {decision_threshold:.4f} "
          f"(FN cost={false_negative_cost:g}, FP cost={false_positive_cost:g})")
    print("\n  HELD-OUT TEST SPLIT")
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]:
        print(f"  {name.upper():10s}: {metrics[f'test_{name}']:.4f}")
    print(metrics["test_classification_report"])

    full_model = _new_calibrated_model(
        build_pipeline(
            model_name=selected["model_name"],
            class_weight=selected["class_weight"],
        ),
        cv=5,
    )
    full_model.fit(X, y)
    full_model.risk_tier_thresholds_ = tier_thresholds
    full_model.decision_threshold_ = decision_threshold
    return full_model, metrics, oof_predictions, test_predictions


def transform_features(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Return the fitted candidate pipeline's transformed features."""
    base = _base_estimator(pipe)
    preprocessor = base.named_steps["preprocessor"]
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return pd.DataFrame(
        transformed,
        index=X.index,
        columns=preprocessor.get_feature_names_out(),
    )


def compute_shap(pipe, X: pd.DataFrame) -> np.ndarray:
    """Explain the selected base estimator's score on its transformed inputs."""
    base = _base_estimator(pipe)
    transformed = transform_features(base, X).to_numpy()
    classifier = base.named_steps["clf"]
    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(
            classifier,
            transformed,
            feature_perturbation="interventional",
        )
    else:
        explainer = shap.TreeExplainer(classifier)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def plot_shap_summary(shap_values: np.ndarray, transformed_X: pd.DataFrame) -> str:
    """Save a summary plot from the selected model's actual encoded inputs."""
    os.makedirs(FIG_DIR, exist_ok=True)
    shap.summary_plot(
        shap_values,
        transformed_X,
        show=False,
        plot_size=None,
        max_display=15,
    )
    plt.title(
        "SHAP Feature Importance - Selected Churn Model",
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


def plot_calibration_curve(y_true, probabilities, brier: float) -> str:
    """Save held-out calibration diagnostics."""
    path = _plot_calibration(y_true, probabilities, brier)
    print(f"[model] Saved calibration curve → {path}")
    return path


def _build_prediction_frame(
    pipe,
    transformed_X: pd.DataFrame,
    shap_values: np.ndarray,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    probabilities = pipe.predict_proba(raw_df_to_features(raw_df))[:, 1]
    abs_shap = np.abs(shap_values)
    top_indices = abs_shap.argmax(axis=1)
    top_drivers = transformed_X.columns.to_numpy()[top_indices]
    top_impacts = shap_values[np.arange(len(shap_values)), top_indices]
    thresholds = getattr(pipe, "risk_tier_thresholds_", None)
    return pd.DataFrame({
        "CustomerID": raw_df["customerID"].to_numpy(),
        "ChurnProbability": np.round(probabilities, 4),
        "RiskTier": [assign_risk_tier(p, thresholds) for p in probabilities],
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


def score_customers(pipe, raw_df: pd.DataFrame) -> pd.DataFrame:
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


def _error_analysis_export(raw_df: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    errors = evaluation.loc[
        evaluation["ActualChurn"] != evaluation["PredictedChurn"]
    ].copy()
    errors.insert(0, "CustomerID", raw_df.loc[errors.index, "customerID"].to_numpy())
    errors["ErrorType"] = np.where(
        errors["ActualChurn"] == "Yes",
        "False Negative",
        "False Positive",
    )
    columns = [
        "CustomerID", "ErrorType", "ActualChurn", "PredictedChurn",
        "ChurnProbability", "Contract", "tenure", "MonthlyCharges",
        "TotalCharges", "PaymentMethod",
    ]
    for column in columns:
        if column in raw_df.columns and column not in errors.columns:
            errors[column] = raw_df.loc[errors.index, column]
    available = [column for column in columns if column in errors.columns]
    return errors[available].reset_index(drop=True)


def run_model(X: pd.DataFrame, y: pd.Series, raw_df: pd.DataFrame):
    """Train, evaluate, explain, score, and save analysis outputs."""
    pipe, metrics, oof_predictions, test_predictions = train_model(X, y)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    for path, predictions in [(OOF_PATH, oof_predictions), (TEST_PATH, test_predictions)]:
        _evaluation_export(raw_df, predictions).to_csv(path, index=False)
        print(f"[model] Evaluation predictions saved → {path}")

    errors = _error_analysis_export(raw_df, test_predictions)
    errors.to_csv(ERROR_PATH, index=False)
    print(f"[model] Test errors saved → {ERROR_PATH}")

    pd.DataFrame(metrics["model_comparison"]).to_csv(MODEL_COMPARISON_PATH, index=False)
    pd.DataFrame(metrics["charge_ratio_ablation"]).to_csv(CHARGE_RATIO_PATH, index=False)
    with open(METRICS_PATH, "w", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2, default=str)

    plot_confusion_matrix(metrics["test_confusion_matrix"])
    plot_calibration_curve(
        y.loc[test_predictions.index],
        test_predictions["ChurnProbability"].to_numpy(),
        metrics["test_brier"],
    )

    transformed_X = transform_features(pipe, X)
    shap_values = compute_shap(pipe, X)
    plot_shap_summary(shap_values, transformed_X)

    pred_df = _build_prediction_frame(pipe, transformed_X, shap_values, raw_df)
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"[model] Scoring output saved → {PRED_PATH}")

    model_path = os.path.join(MODELS_DIR, "churn_model.pkl")
    joblib.dump(pipe, model_path)
    print(f"[model] Model saved → {model_path}")

    return pipe, metrics, pred_df, shap_values

