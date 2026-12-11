# Customer Churn Analysis & Retention Strategy

## Project scope

This project analyzes the IBM Telco Customer Churn benchmark: 7,043 customer records with 21 original columns. Each row is a customer snapshot with a Yes/No churn label.

There are no signup dates, event dates, or monthly customer histories. The model classifies the snapshot label; it does not establish advance warning before cancellation.

## Pipeline and model evaluation

- Validate the input schema, customer IDs, target values, recognized categories, and numeric ranges.
- Engineer tenure bands, charge_ratio, and a service_count across base-service and add-on fields.
- Load raw records into SQLite and run five SQL summaries.
- Compare Logistic Regression and Random Forest, each with and without class weighting, using stratified 5-fold cross-validation on the training partition. Resampling has not been evaluated in this version.
- Select the candidate by mean training-fold PR-AUC.
- Fit sigmoid probability calibration using training folds. Choose a decision threshold by weighted error cost on calibrated training out-of-fold predictions. The default FN and FP costs are equal normalized units, not measured business economics.
- Use training out-of-fold probability percentiles (P50/P75/P90) for relative score bands. These are ranking groups, not fixed churn-probability cutoffs.
- Keep the stratified held-out test partition untouched until final evaluation. Report accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, calibration curve, and confusion matrix.
- Export held-out false positives and false negatives with a small set of customer features for error review.
- Compare training-fold PR-AUC and ROC-AUC with and without charge_ratio.
- Generate SHAP explanations for the selected base classifier. SHAP describes the base model score before the final probability calibration and does not establish behavioral causes.

Candidate comparison, charge_ratio ablation, and evaluation metrics are written to reports/model_comparison.csv, reports/charge_ratio_ablation.csv, and reports/model_evaluation.json each time the pipeline runs.

## Latest pipeline run

The selected model was unweighted Logistic Regression because it had the highest mean training CV PR-AUC. Class weighting increased churn recall substantially but reduced precision; Random Forest scored lower on PR-AUC in this comparison.

| Candidate | CV PR-AUC | CV ROC-AUC | CV churn recall |
|---|---:|---:|---:|
| Logistic Regression, no class weight | 0.6729 ± 0.0195 | 0.8503 ± 0.0121 | 0.5398 |
| Logistic Regression, balanced | 0.6719 ± 0.0197 | 0.8502 ± 0.0120 | 0.8020 |
| Random Forest, no class weight | 0.6511 ± 0.0207 | 0.8404 ± 0.0101 | 0.4970 |
| Random Forest, balanced subsample | 0.6510 ± 0.0250 | 0.8414 ± 0.0095 | 0.6709 |

The selected candidate's CV comparison scores use the estimator's default 0.50 cutoff. The calibrated held-out test metrics use a 0.4923 cutoff selected from training OOF predictions with equal normalized FN and FP costs:

| Held-out test metric | Result |
|---|---:|
| Accuracy | 0.8084 |
| Precision | 0.6711 |
| Recall | 0.5455 |
| F1 | 0.6018 |
| ROC-AUC | 0.8486 |
| PR-AUC | 0.6695 |
| Brier score | 0.1343 |

Held-out confusion matrix: [[935, 100], [170, 204]] in TN, FP, FN, TP order. The default equal error costs are illustrative, not measured business costs. Changing that cost ratio changes the threshold.

The training-fold charge_ratio ablation produced CV PR-AUC 0.6729 with the feature and 0.6650 without it (delta +0.0079); CV ROC-AUC was 0.8503 vs 0.8478. This is a small predictive contribution in this split, not proof that charge_ratio is independent of tenure or causally meaningful.

## Business analysis boundaries

- Tenure bands are not acquisition cohorts. The SQL, EDA chart, and dashboard report current active share by tenure band for the available snapshot.
- MonthlyCharges summed over churn-labeled records is the monthly charge run-rate associated with those records. TotalCharges is historical spend. Neither is a measured future revenue loss.
- The What-If simulator targets active customers in high relative score bands. Offer acceptance, incremental retention lift, gross margin, horizon, and campaign cost are inputs. Net benefit and ROI are hypothetical scenario results, not measured campaign performance.
- The Value & Forecast dashboard shows proxy CLV from monthly charges, user-supplied gross margin and remaining months, and a user-entered CAC. Its monthly revenue forecast uses a user-supplied attrition assumption; it does not infer a monthly churn rate from the snapshot label.
- Service breadth is used only as an engagement proxy because the benchmark has no usage or activity history.
- Segment relationships and SHAP attributions are associations or model explanations, not proof that a contract, service, or payment method causes churn.

## Outputs

- Five SQLite query result tables
- EDA charts, a SHAP figure, held-out confusion matrix, and calibration curve under reports/figures
- Training out-of-fold, held-out test, and held-out error CSV files under data/processed
- Model comparison, charge_ratio ablation, and model evaluation summary under reports
- Scoring output without ActualChurn
- Fitted preprocessing/model/calibration object at reports/churn_model.pkl
- PDF report and five-tab Plotly Dash dashboard

## Remaining data needed for operational use

- Dated customer snapshots with a defined future churn horizon for time-based validation
- Actual missed-churn and false-alarm costs for decision thresholds
- Experimentally measured offer acceptance and incremental retention lift
- Gross margin, customer lifetime, and acquisition-cost data for financial estimates

## Software and deployment

- The PDF generator uses Unicode-capable DejaVu Sans fonts shipped with Matplotlib rather than Windows-only font paths.
- Dash debug mode is off by default. Host, port, and local debug mode can be configured through environment variables.
- GitHub Actions installs the development requirements and runs the existing pytest suite.
- Docker Compose provides a one-shot pipeline service followed by the FastAPI scoring service and Dash dashboard. The dashboard runs under Gunicorn in the container. Data and reports persist in named volumes, and host ports bind to localhost by default.
- FastAPI validates raw records, excludes actual churn labels, and records only prediction IDs, timestamps, probabilities, and decisions for monitoring. A protected feedback endpoint accepts later outcomes; monitoring reports score drift and evaluation metrics after enough labels arrive.
- The Compose stack is self-hostable. A public cloud deployment still requires a selected provider, persistent storage, TLS, and access control. The scoring route has no built-in authentication and must not be exposed directly to an untrusted network.

