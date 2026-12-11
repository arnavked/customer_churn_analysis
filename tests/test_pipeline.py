import pandas as pd
import pytest
import requests

from src import data_loader, preprocessing
from src.data_loader import validate_raw_data
from src.model import assign_risk_tier, build_pipeline, score_customers, train_model
from src.preprocessing import clean_and_engineer, get_feature_matrix


def make_telco_rows(n=50):
    rows = []
    payment_methods = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    contracts = ["Month-to-month", "One year", "Two year"]
    for i in range(n):
        phone = "No" if i % 4 == 0 else "Yes"
        internet = ["DSL", "Fiber optic", "No"][i % 3]
        no_internet = internet == "No"
        rows.append({
            "customerID": f"TEST-{i:04d}",
            "gender": "Female" if i % 2 == 0 else "Male",
            "SeniorCitizen": i % 2,
            "Partner": "Yes" if i % 3 == 0 else "No",
            "Dependents": "Yes" if i % 4 == 0 else "No",
            "tenure": i % 73,
            "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else ("Yes" if i % 2 else "No"),
            "InternetService": internet,
            "OnlineSecurity": "No internet service" if no_internet else ("Yes" if i % 2 else "No"),
            "OnlineBackup": "No internet service" if no_internet else ("Yes" if i % 3 else "No"),
            "DeviceProtection": "No internet service" if no_internet else ("Yes" if i % 4 else "No"),
            "TechSupport": "No internet service" if no_internet else ("Yes" if i % 5 else "No"),
            "StreamingTV": "No internet service" if no_internet else ("Yes" if i % 2 else "No"),
            "StreamingMovies": "No internet service" if no_internet else ("Yes" if i % 3 else "No"),
            "Contract": contracts[i % len(contracts)],
            "PaperlessBilling": "Yes" if i % 2 else "No",
            "PaymentMethod": payment_methods[i % len(payment_methods)],
            "MonthlyCharges": float(25 + (i % 60)),
            "TotalCharges": " " if i == 0 else str(float(25 + (i % 60)) * (i % 73)),
            "Churn": "Yes" if i % 3 == 0 else "No",
        })
    return pd.DataFrame(rows)


def test_validation_accepts_dataset_blank_total_charges_and_unlabeled_scoring_rows():
    rows = make_telco_rows()
    validate_raw_data(rows)
    validate_raw_data(rows.drop(columns="Churn"), require_target=False)


def test_download_creates_parent_directory_and_reports_request_failures(monkeypatch, tmp_path):
    raw_path = tmp_path / "new" / "raw" / "telco.csv"
    monkeypatch.setattr(data_loader, "RAW_PATH", str(raw_path))

    class Response:
        content = b"customerID,Churn\nTEST-1,No\n"

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr(data_loader.requests, "get", lambda *args, **kwargs: Response())
    data_loader.download_dataset()
    assert raw_path.read_bytes() == Response.content

    raw_path.unlink()

    def failed_request(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(data_loader.requests, "get", failed_request)
    with pytest.raises(RuntimeError, match="Failed to download dataset"):
        data_loader.download_dataset()


def test_database_and_processed_output_create_parent_directories(monkeypatch, tmp_path):
    database_path = tmp_path / "db" / "nested" / "churn.db"
    monkeypatch.setattr(data_loader, "DB_PATH", str(database_path))
    connection = data_loader.load_to_sqlite(make_telco_rows(4))
    assert database_path.exists()
    assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 4
    connection.close()

    processed_path = tmp_path / "processed" / "nested" / "churn_clean.csv"
    monkeypatch.setattr(preprocessing, "PROCESSED_PATH", str(processed_path))
    preprocessing.save_processed(pd.DataFrame({"value": [1, 2]}))
    assert processed_path.exists()


def test_validation_rejects_invalid_target_duplicate_ids_and_bad_tenure():
    rows = make_telco_rows()
    invalid_target = rows.copy()
    invalid_target.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Churn has unsupported values"):
        validate_raw_data(invalid_target)

    duplicate_id = rows.copy()
    duplicate_id.loc[1, "customerID"] = duplicate_id.loc[0, "customerID"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_raw_data(duplicate_id)

    bad_tenure = rows.copy()
    bad_tenure.loc[0, "tenure"] = 90
    with pytest.raises(ValueError, match="tenure"):
        validate_raw_data(bad_tenure)


def test_preprocessing_preserves_categories_for_pipeline_and_supports_unlabeled_rows():
    rows = make_telco_rows()
    engineered = clean_and_engineer(rows)
    X, y = get_feature_matrix(engineered)
    assert len(X) == len(y) == len(rows)
    assert "Contract" in X.columns
    assert "Contract_Month-to-month" not in X.columns

    scoring = clean_and_engineer(rows.drop(columns="Churn"))
    scoring_X, scoring_y = get_feature_matrix(scoring)
    assert len(scoring_X) == len(rows)
    assert scoring_y is None


def test_scoring_uses_fitted_schema_and_does_not_export_actual_churn():
    rows = make_telco_rows()
    engineered = clean_and_engineer(rows)
    X, y = get_feature_matrix(engineered)
    model = build_pipeline().fit(X, y)

    # This batch omits several categories that are present in the training set.
    unlabeled = rows.drop(columns="Churn").iloc[:5].copy()
    unlabeled.loc[unlabeled.index[0], "customerID"] += " "
    unlabeled.loc[unlabeled.index[0], "Contract"] += " "
    scored = score_customers(model, unlabeled)
    assert len(scored) == len(unlabeled)
    assert scored["CustomerID"].tolist() == rows.loc[unlabeled.index, "customerID"].tolist()
    assert scored["ChurnProbability"].between(0, 1).all()
    assert "ActualChurn" not in scored.columns
    assert scored["TopDriver"].notna().all()


def test_train_model_returns_oof_and_held_out_predictions():
    rows = make_telco_rows()
    engineered = clean_and_engineer(rows)
    X, y = get_feature_matrix(engineered)
    _, metrics, oof_predictions, test_predictions = train_model(X, y)

    assert len(oof_predictions) + len(test_predictions) == len(rows)
    assert set(oof_predictions.index).isdisjoint(test_predictions.index)
    assert 0 <= metrics["test_roc_auc"] <= 1
    assert 0 <= metrics["test_pr_auc"] <= 1
    assert len(metrics["test_confusion_matrix"]) == 2
    assert "ChurnProbability" in oof_predictions.columns
    assert "ActualChurn" in test_predictions.columns


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "LOW"),
        (0.2499, "LOW"),
        (0.25, "MEDIUM"),
        (0.50, "HIGH"),
        (0.75, "CRITICAL"),
        (1.0, "CRITICAL"),
    ],
)
def test_risk_tier_boundaries(probability, expected):
    assert assign_risk_tier(probability) == expected
