"""Lightweight SQLite monitoring for prediction drift and delayed outcomes."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import os
import sqlite3

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


MIN_DRIFT_SAMPLE = 100
MIN_LABELED_SAMPLE = 20


class MonitoringStore:
    """Store scores and later labels without retaining raw customer features."""

    def __init__(self, database_path: str, reference_probabilities=()):
        self.database_path = os.path.abspath(database_path)
        os.makedirs(os.path.dirname(self.database_path), exist_ok=True)
        self.reference_probabilities = self._valid_probabilities(reference_probabilities)
        self._initialize()

    @staticmethod
    def _valid_probabilities(values) -> np.ndarray:
        values = np.asarray(list(values), dtype=float)
        return values[np.isfinite(values) & (values >= 0) & (values <= 1)]

    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1),
                    predicted_churn INTEGER NOT NULL CHECK(predicted_churn IN (0, 1)),
                    actual_churn INTEGER CHECK(actual_churn IN (0, 1))
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_created_at "
                "ON predictions(created_at)"
            )
            connection.commit()

    def record_predictions(self, records) -> None:
        if not records:
            return
        with closing(self._connect()) as connection:
            with connection:
                connection.executemany(
                    """
                    INSERT INTO predictions
                        (prediction_id, created_at, probability, predicted_churn)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            str(record["prediction_id"]),
                            record["created_at"],
                            float(record["probability"]),
                            int(record["predicted_churn"]),
                        )
                        for record in records
                    ],
                )

    def record_outcomes(self, records) -> int:
        records = [(str(prediction_id), int(bool(churned)))
                   for prediction_id, churned in records]
        identifiers = [prediction_id for prediction_id, _ in records]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("An outcome batch cannot contain duplicate prediction IDs.")

        with closing(self._connect()) as connection:
            with connection:
                for prediction_id, churned in records:
                    row = connection.execute(
                        "SELECT actual_churn FROM predictions WHERE prediction_id = ?",
                        (prediction_id,),
                    ).fetchone()
                    if row is None:
                        raise KeyError(f"Unknown prediction ID: {prediction_id}")
                    if row["actual_churn"] is not None and row["actual_churn"] != churned:
                        raise ValueError(
                            f"Prediction {prediction_id} already has a different outcome."
                        )
                connection.executemany(
                    "UPDATE predictions SET actual_churn = ? WHERE prediction_id = ?",
                    [(churned, prediction_id) for prediction_id, churned in records],
                )
        return len(records)

    @staticmethod
    def _population_stability_index(reference, current):
        if len(reference) < MIN_DRIFT_SAMPLE or len(current) < MIN_DRIFT_SAMPLE:
            return None

        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
        if len(edges) < 3:
            edges = np.linspace(0, 1, 11)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        reference_counts = np.histogram(reference, bins=edges)[0].astype(float)
        current_counts = np.histogram(current, bins=edges)[0].astype(float)
        epsilon = 1e-6
        bin_count = len(reference_counts)
        reference_share = (reference_counts + epsilon) / (
            reference_counts.sum() + epsilon * bin_count
        )
        current_share = (current_counts + epsilon) / (
            current_counts.sum() + epsilon * bin_count
        )
        return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))

    def summary(self, window_days: int = 30) -> dict:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT probability, predicted_churn, actual_churn
                FROM predictions
                WHERE created_at >= ?
                ORDER BY created_at
                """,
                (cutoff,),
            ).fetchall()

        probabilities = np.asarray([row["probability"] for row in rows], dtype=float)
        predictions = np.asarray([row["predicted_churn"] for row in rows], dtype=int)
        labeled_rows = [row for row in rows if row["actual_churn"] is not None]
        actual = np.asarray([row["actual_churn"] for row in labeled_rows], dtype=int)
        labeled_predictions = np.asarray(
            [row["predicted_churn"] for row in labeled_rows], dtype=int
        )
        labeled_probabilities = np.asarray(
            [row["probability"] for row in labeled_rows], dtype=float
        )

        psi = self._population_stability_index(self.reference_probabilities, probabilities)
        if psi is None:
            drift_status = "INSUFFICIENT_DATA"
        elif psi < 0.10:
            drift_status = "LOW"
        elif psi < 0.25:
            drift_status = "MODERATE"
        else:
            drift_status = "HIGH"

        performance = None
        performance_status = "awaiting_labeled_outcomes"
        if len(actual) >= MIN_LABELED_SAMPLE:
            performance = {
                "accuracy": float(accuracy_score(actual, labeled_predictions)),
                "precision": float(precision_score(actual, labeled_predictions, zero_division=0)),
                "recall": float(recall_score(actual, labeled_predictions, zero_division=0)),
                "f1": float(f1_score(actual, labeled_predictions, zero_division=0)),
                "brier": float(brier_score_loss(actual, labeled_probabilities)),
                "roc_auc": (
                    float(roc_auc_score(actual, labeled_probabilities))
                    if np.unique(actual).size == 2 else None
                ),
                "pr_auc": (
                    float(average_precision_score(actual, labeled_probabilities))
                    if np.unique(actual).size == 2 else None
                ),
            }
            performance_status = (
                "ready" if np.unique(actual).size == 2
                else "awaiting_both_outcome_classes"
            )

        return {
            "window_days": window_days,
            "prediction_count": int(len(rows)),
            "labeled_prediction_count": int(len(labeled_rows)),
            "predicted_churn_rate": (
                float(predictions.mean()) if len(predictions) else None
            ),
            "observed_churn_rate": float(actual.mean()) if len(actual) else None,
            "score_distribution_psi": psi,
            "prediction_drift_status": drift_status,
            "performance_status": performance_status,
            "performance": performance,
            "monitoring_notes": [
                "Prediction drift compares recent score distributions with training OOF scores.",
                "Drift labels use heuristic PSI bands and are not a formal alerting policy.",
                "Performance is reported only after at least 20 outcomes are received.",
                "This store keeps prediction scores and labels, not raw customer features.",
            ],
        }
