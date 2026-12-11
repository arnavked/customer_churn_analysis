"""FastAPI service for validated churn scoring and delayed-outcome monitoring."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from src.model import assign_risk_tier, raw_df_to_features
from src.monitoring import MonitoringStore


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", ROOT_DIR / "reports" / "churn_model.pkl"))
METRICS_PATH = Path(os.getenv("CHURN_METRICS_PATH", ROOT_DIR / "reports" / "model_evaluation.json"))
BASELINE_PATH = Path(
    os.getenv(
        "MONITORING_BASELINE_PATH",
        ROOT_DIR / "data" / "processed" / "churn_oof_predictions.csv",
    )
)
MONITOR_DB_PATH = Path(
    os.getenv("CHURN_MONITOR_DB", ROOT_DIR / "data" / "monitoring.sqlite3")
)
LOGGER = logging.getLogger("customer_churn_api")


class CustomerRecord(BaseModel):
    """One raw Telco-style customer record; Churn is intentionally excluded."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customerID: str | None = Field(default=None, min_length=1, max_length=100)
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)


class PredictionRequest(BaseModel):
    records: list[CustomerRecord] = Field(min_length=1, max_length=500)


class PredictionItem(BaseModel):
    prediction_id: UUID
    customerID: str
    churn_probability: float
    predicted_churn: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class PredictionResponse(BaseModel):
    decision_threshold: float
    predictions: list[PredictionItem]
    monitoring_saved: bool


class OutcomeRecord(BaseModel):
    prediction_id: UUID
    churned: bool


class OutcomeRequest(BaseModel):
    outcomes: list[OutcomeRecord] = Field(min_length=1, max_length=1000)


class OutcomeResponse(BaseModel):
    outcomes_recorded: int


def _reference_probabilities():
    if not BASELINE_PATH.is_file():
        return []
    try:
        frame = pd.read_csv(BASELINE_PATH)
        return frame.get("ChurnProbability", pd.Series(dtype=float)).dropna().tolist()
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        LOGGER.exception("Could not load the training OOF score baseline.")
        return []


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run python main.py before starting the API."
        )
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load churn model at {MODEL_PATH}: {exc}") from exc

    metrics = {}
    if METRICS_PATH.is_file():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read model metrics at {METRICS_PATH}: {exc}") from exc

    application.state.model = model
    application.state.decision_threshold = float(
        metrics.get("decision_threshold", getattr(model, "decision_threshold_", 0.5))
    )
    application.state.risk_tier_thresholds = metrics.get(
        "risk_tier_thresholds",
        getattr(model, "risk_tier_thresholds_", None),
    )
    application.state.monitor = MonitoringStore(
        str(MONITOR_DB_PATH), _reference_probabilities()
    )
    yield


app = FastAPI(
    title="Customer Churn Scoring API",
    version="1.0.0",
    description=(
        "Validated batch scoring for the Telco churn benchmark. "
        "Churn labels are never accepted by the scoring endpoint."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.model is not None,
        "decision_threshold": request.app.state.decision_threshold,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    records = []
    for item in payload.records:
        record = item.model_dump()
        if record.get("customerID") is None:
            record["customerID"] = f"API-{uuid4().hex}"
        records.append(record)

    try:
        features = raw_df_to_features(pd.DataFrame(records))
        probabilities = request.app.state.model.predict_proba(features)[:, 1]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    now = datetime.now(timezone.utc).isoformat()
    results = []
    monitoring_rows = []
    for record, probability in zip(records, probabilities):
        score = float(np.clip(probability, 0.0, 1.0))
        predicted_churn = score >= request.app.state.decision_threshold
        prediction_id = uuid4()
        results.append(
            PredictionItem(
                prediction_id=prediction_id,
                customerID=record["customerID"],
                churn_probability=score,
                predicted_churn=predicted_churn,
                risk_tier=assign_risk_tier(
                    score, request.app.state.risk_tier_thresholds
                ),
            )
        )
        monitoring_rows.append(
            {
                "prediction_id": str(prediction_id),
                "created_at": now,
                "probability": score,
                "predicted_churn": int(predicted_churn),
            }
        )

    monitoring_saved = True
    try:
        request.app.state.monitor.record_predictions(monitoring_rows)
    except sqlite3.Error:
        monitoring_saved = False
        LOGGER.exception("Could not persist prediction monitoring records.")

    return PredictionResponse(
        decision_threshold=request.app.state.decision_threshold,
        predictions=results,
        monitoring_saved=monitoring_saved,
    )


def require_monitoring_access(
    x_monitoring_token: str | None = Header(default=None),
) -> None:
    expected = os.getenv("MONITORING_API_KEY", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Monitoring feedback is disabled until MONITORING_API_KEY is configured.",
        )
    if x_monitoring_token is None or not hmac.compare_digest(x_monitoring_token, expected):
        raise HTTPException(status_code=401, detail="A valid X-Monitoring-Token is required.")


@app.post(
    "/outcomes",
    response_model=OutcomeResponse,
    dependencies=[Depends(require_monitoring_access)],
)
def record_outcomes(payload: OutcomeRequest, request: Request):
    records = [
        (str(item.prediction_id), item.churned)
        for item in payload.outcomes
    ]
    try:
        count = request.app.state.monitor.record_outcomes(records)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return OutcomeResponse(outcomes_recorded=count)


@app.get(
    "/monitoring/summary",
    dependencies=[Depends(require_monitoring_access)],
)
def monitoring_summary(
    request: Request,
    window_days: int = Query(default=30, ge=1, le=365),
):
    return request.app.state.monitor.summary(window_days=window_days)
