# Customer Churn Analysis & Retention Strategy

> **Python · SQL · scikit-learn · SHAP · Plotly Dash**

A reproducible portfolio project for analyzing and classifying churn labels in the IBM Telco customer snapshot. It includes data checks, feature engineering, SQL summaries, a logistic-regression baseline, held-out evaluation, SHAP explanations, a dashboard, and a PDF report.

This benchmark has one customer snapshot and a churn label. It does **not** contain event dates or a future prediction horizon, so the model is not validated as an early-warning system.

## What the pipeline produces

- SQL churn and charge summaries by contract, tenure band, internet service, and payment method
- EDA charts and a tenure-band retention summary
- 5-fold cross-validation and out-of-fold predictions on the training partition
- Metrics and a confusion matrix on a held-out test partition
- A model pipeline that contains imputation, scaling, and one-hot encoding
- churn_predictions.csv for scoring records, without the actual churn label
- Separate churn_oof_predictions.csv and churn_test_predictions.csv evaluation files, which include labels
- A SHAP summary, PDF report, and four-tab Plotly Dash dashboard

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
| service_count | Count of active phone, internet, line, and add-on service fields |
| TotalCharges | Blank values are imputed as MonthlyCharges × tenure |

Raw records are checked for the required schema, unique customer IDs, valid churn labels, recognized categories, and valid numeric ranges. Blank TotalCharges values are allowed and imputed.

## Model and evaluation

| Detail | Implementation |
|---|---|
| Baseline | Logistic Regression with class weighting |
| Numeric features | Median imputation and standard scaling |
| Categorical features | Most-frequent imputation and one-hot encoding with unknown categories ignored |
| Validation | Stratified 80/20 train/test split; 5-fold CV and OOF predictions on the training partition |
| Test metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix |
| Risk tiers | Provisional score bands at 25%, 50%, and 75%; probabilities are not calibrated |

The final model is refit on the full benchmark for scoring. Scores generated for those same benchmark records are in-sample and should not be used as evidence of generalization. The separate test and out-of-fold files are the evaluation outputs.

To score an unlabeled batch with the saved model:

    import joblib
    import pandas as pd
    from src.model import score_customers

    model = joblib.load("reports/churn_model.pkl")
    incoming = pd.read_csv("new_customers.csv")  # customer fields; Churn is optional
    scores = score_customers(model, incoming)

## SQL and dashboard notes

The benchmark has no signup dates or historical monthly states. The SQL and heatmap group current records by tenure; they are **tenure-based retention summaries**, not acquisition-cohort retention curves.

The What-If tab is an illustrative scenario calculator. Its assumed churn reduction is user-supplied and is not an experimentally measured intervention effect or campaign ROI.

## Limitations and next steps

- Add dated customer snapshots and a future churn window to validate advance warning.
- Calibrate probabilities and choose action thresholds using intervention costs.
- Compare the logistic-regression baseline with other models and imbalance strategies.
- Replace tenure bands with true acquisition cohorts if signup and status history become available.
- Validate retention offers with eligible active customers, acceptance, uplift, and gross margin data.

Business findings from this benchmark are associations, not proof that a particular service, payment method, or contract causes churn.
