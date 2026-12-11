# Customer Churn Analysis & Retention Strategy

> **Python · SQL · scikit-learn · SHAP · FastAPI · Plotly Dash · Docker**

A reproducible portfolio project for analyzing churn labels in the IBM Telco customer snapshot. It includes data checks, feature engineering, SQL summaries, Logistic Regression and Random Forest comparisons, calibrated held-out evaluation, SHAP explanations, scenario analysis, a dashboard, and a PDF report.

This benchmark has one customer snapshot and a churn label. It does **not** contain event dates or a future prediction horizon, so the model is not validated as an early-warning system.

## What the pipeline produces

- SQL churn and charge summaries by contract, tenure band, internet service, and payment method. Churned-customer monthly charges are labelled as an associated run-rate, not future revenue lost.
- EDA charts and current active-share summaries by tenure band; these are not acquisition cohorts
- Candidate model and class-weight comparisons using 5-fold CV on the training partition
- Calibrated out-of-fold probabilities, cost-based threshold scenarios, a calibration curve, and Brier score
- A held-out error file for reviewing false positives and false negatives
- Metrics and a confusion matrix on a held-out test partition
- A model pipeline that contains imputation, scaling, and one-hot encoding
- churn_predictions.csv for scoring records, without the actual churn label
- Separate churn_oof_predictions.csv and churn_test_predictions.csv evaluation files, which include labels
- A SHAP summary, PDF report, and five-tab Plotly Dash dashboard

## Quick start

    pip install -r requirements.txt
    python main.py
    python dashboard/app.py

Open the dashboard at http://localhost:8050.

For the automated checks:

    pip install -r requirements-dev.txt
    python -m pytest

The pipeline creates the required data and report directories. It downloads the benchmark CSV if it is not already present.

## Dataset and feature engineering

The project uses the IBM Telco Customer Churn benchmark (7,043 customer records and 21 original columns). The model target is the snapshot's Churn label (Yes or No).

| Feature | Description |
|---|---|
| tenure_group | Tenure bands used for summaries and as a categorical model feature |
| charge_ratio | MonthlyCharges / TotalCharges; a proxy related to tenure and current spend |
| service_count | Count of active base-service and add-on fields: PhoneService, MultipleLines, InternetService, and six add-on fields. It is not an add-on-only count. |
| TotalCharges | Blank values are imputed as MonthlyCharges × tenure |

Raw records are checked for the required schema, unique customer IDs, valid churn labels, recognized categories, and valid numeric ranges. Blank TotalCharges values are allowed and imputed.

## Model and evaluation

| Detail | Implementation |
|---|---|
| Candidates | Logistic Regression and Random Forest, each compared with and without class weighting |
| Numeric features | Median imputation and standard scaling |
| Categorical features | Most-frequent imputation and one-hot encoding with unknown categories ignored |
| Validation | Stratified 80/20 train/test split; 5-fold CV and OOF predictions on the training partition |
| Candidate selection | Highest mean PR-AUC in 5-fold CV on the training partition |
| Calibration | Sigmoid calibration fitted within training folds; report includes held-out Brier score and calibration curve |
| Test metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, and confusion matrix |
| Decision threshold | Selected by weighted error cost on cross-validated training predictions; the default uses equal relative costs until business costs are supplied |
| Risk score bands | P50, P75, and P90 thresholds from training OOF probabilities; they are relative score ranks, not absolute churn probabilities |
| Feature analysis | Training-fold ablation compares CV PR-AUC with and without charge_ratio |

The final selected model and calibrator are refit on the full benchmark for scoring. Scores generated for those same benchmark records are in-sample and should not be used as evidence of generalization. The separate test and out-of-fold files are the evaluation outputs. Candidate selection, threshold tuning, and the charge_ratio ablation use only the training partition; the held-out test set remains for final evaluation. This version compares unweighted models with class-weighted models; it does not evaluate resampling.

SHAP values explain the selected base classifier score before the final sigmoid calibration. They explain model behavior, not customer causes.

To score an unlabeled batch with the saved model:

    import joblib
    import pandas as pd
    from src.model import score_customers

    model = joblib.load("reports/churn_model.pkl")
    incoming = pd.read_csv("new_customers.csv")  # customer fields; Churn is optional
    scores = score_customers(model, incoming)

## SQL and dashboard notes

The benchmark has no signup dates or historical monthly states. The SQL and dashboard group current records by tenure; they are **tenure-band status summaries**, not acquisition-cohort retention curves.

TotalCharges is historical spend. MonthlyCharges on churn-labeled rows is the monthly charge amount associated with those records in the snapshot; neither measure establishes future revenue lost. Future revenue at risk needs dated customer states and an explicit forecast horizon.

The What-If tab targets active customers in selected high-score bands. It asks for offer acceptance, incremental retention lift, discount, gross margin, horizon, and campaign cost. Its retention lift is an assumption, not a causal estimate. The displayed net benefit and ROI are scenario results, not measured campaign performance.

The Value & Forecast tab shows a proxy CLV calculated from monthly charges, an assumed gross margin, and user-supplied remaining months. CAC is also a user input. The revenue forecast applies a user-supplied monthly attrition assumption; it does not treat the snapshot churn label as a monthly rate. Service breadth is shown as an engagement proxy, not observed usage.

## Limitations and next steps

- Add dated customer snapshots and a future churn window to validate advance warning.
- Replace normalized threshold cost defaults with observed intervention and missed-churn costs.
- Validate calibrated probabilities and model rankings on later dated customer snapshots.
- Evaluate a resampling method if the training-only class-weight comparison does not meet a stated recall or cost objective.
- Replace tenure bands with true acquisition cohorts if signup and status history become available.
- Replace scenario inputs with measured offer acceptance, incremental lift, gross margin, CLV, and CAC data.

Business findings from this benchmark are associations, not proof that a particular service, payment method, or contract causes churn.

## API, monitoring, CI, and deployment

The optional FastAPI service scores batches of up to 500 raw customer records. It validates the Telco fields, does not accept Churn labels, and returns a probability, thresholded decision, and learned risk tier. Run the training pipeline first so the model artifact exists:

    python -m uvicorn churn_api.main:app --host 127.0.0.1 --port 8000

The health endpoint is at /health and the local API schema is at /docs. Prediction requests are recorded in a local SQLite database with only a prediction ID, timestamp, score, and predicted class. Raw customer features are not saved by the monitor. The protected /outcomes endpoint accepts delayed labels, and /monitoring/summary reports score-distribution drift against training OOF scores plus performance metrics when at least 20 outcomes have arrived. Set MONITORING_API_KEY to enable those two endpoints; both require the X-Monitoring-Token header. PSI bands are heuristic indicators, not a validated alert policy.

GitHub Actions runs the existing pytest suite on pushes to main, pull requests, and manual workflow runs.

To run the whole stack in Docker Compose, copy .env.example to .env, set a long random MONITORING_API_KEY if delayed-outcome monitoring is needed, and run:

    docker compose up --build

Compose runs the data pipeline first, then starts the API and dashboard with persistent data and report volumes. By default, ports 8000 and 8050 bind to localhost. See DEPLOYMENT.md for server setup and the security requirements before exposing services through a reverse proxy.

The Docker Compose setup is intended for a Docker host. For Vercel container deployment, see [VERCEL_DEPLOY.md](VERCEL_DEPLOY.md). Monitoring history on Vercel uses temporary storage and is not durable.
