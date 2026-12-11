# Customer Churn Analysis & Retention Strategy

## Project scope

This project analyzes the IBM Telco Customer Churn benchmark: 7,043 customer records with 21 original columns. Each row is one customer snapshot with a Yes/No churn label.

The benchmark contains no signup dates, event dates, or monthly customer histories. The model is a static churn-label classifier; these results do not establish advance warning before cancellation.

## Pipeline

- Validate the input schema, customer IDs, target values, recognized categories, and numeric ranges.
- Engineer tenure bands, charge ratio, and a service count.
- Load the raw records into SQLite and run five SQL summaries.
- Fit a Logistic Regression baseline with imputation, scaling, and one-hot encoding learned inside a scikit-learn ColumnTransformer.
- Evaluate with 5-fold cross-validation and out-of-fold probabilities on the training partition, plus a separate held-out test partition.
- Save evaluation predictions separately from the scoring export.
- Generate SHAP explanations, charts, a PDF report, and a Plotly Dash dashboard.

## Latest evaluation run

The stratified split placed 5,634 records in the training partition and 1,409 in the held-out test partition. Cross-validation and its out-of-fold predictions use only the training partition.

| Metric | 5-fold CV on training partition | Held-out test |
|---|---:|---:|
| Accuracy | 0.7503 ± 0.0117 | 0.7346 |
| Precision | 0.5191 ± 0.0147 | 0.5000 |
| Recall | 0.8020 ± 0.0289 | 0.8021 |
| F1 | 0.6301 ± 0.0184 | 0.6160 |
| ROC-AUC | 0.8502 ± 0.0120 | 0.8483 |
| PR-AUC | 0.6719 ± 0.0197 | 0.6684 |

At the provisional 0.50 threshold, the held-out confusion matrix is [[735, 300], [74, 300]] in [TN, FP], [FN, TP] order.

After evaluation, the final model is refit on the full benchmark. Its churn_predictions.csv contains scores and explanations but no ActualChurn field; scores for these benchmark records are in-sample and are not the evaluation results. Use churn_oof_predictions.csv and churn_test_predictions.csv for evaluation.

The 0.50 classification threshold and 25%, 50%, and 75% risk tiers are provisional. Probabilities are not calibrated, and thresholds have not been optimized against intervention costs.

## Business interpretation limits

- Tenure groups are not acquisition cohorts. The data does not support month-over-month cohort retention curves.
- MonthlyCharges summed across churn-labeled records is a charge run-rate associated with those records, not a measured future revenue loss.
- TotalCharges is historical spend, not future revenue at risk.
- The What-If tab is an assumption-driven scenario calculator. It does not measure causal retention lift or prove campaign ROI.
- Segment relationships are associations in this dataset, not proof that a contract, service, or payment method causes churn.

## Outputs

- Five SQLite query result tables
- EDA and SHAP figures in reports/figures
- churn_oof_predictions.csv and churn_test_predictions.csv for evaluation
- churn_predictions.csv for scoring records
- reports/churn_model.pkl with the fitted preprocessing and classifier pipeline
- reports/churn_report.pdf
- Four-tab dashboard in dashboard/app.py

## Next steps

Calibrate probabilities, choose intervention thresholds using business costs, compare candidate models and imbalance strategies, validate offers on eligible active customers, and obtain dated customer histories before presenting the system as an early-warning model.
