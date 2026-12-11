<div align="center">

# Customer Churn Analysis

**Understand churn patterns. Evaluate risk. Explore retention scenarios.**

[![Open Dashboard](https://img.shields.io/badge/Open_Dashboard-Live_on_Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://customerchurnanalysis-ten.vercel.app/)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/arnavked/customer_churn_analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/arnavked/customer_churn_analysis/actions/workflows/ci.yml)
[![Vercel Container](https://img.shields.io/badge/Vercel-Container-000000?logo=vercel&logoColor=white)](VERCEL_DEPLOY.md)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E)](https://scikit-learn.org/)
[![Plotly Dash](https://img.shields.io/badge/Dashboard-Plotly%20Dash-3F4F75)](https://dash.plotly.com/)

</div>

---

A reproducible analysis of the IBM Telco Customer Churn snapshot, with SQL summaries, a model pipeline, an interactive dashboard, and an optional scoring API.

> **Scope:** The data contains one customer snapshot, not dated customer history. The model classifies the recorded churn label; it has not been validated to forecast future churn.

## Why this project?

Churn analysis can help a team understand how customer characteristics relate to cancellation. This project combines data checks, SQL summaries, machine learning, model explanations, and scenario planning in one reproducible workflow.

The analysis is designed to keep its claims clear:

- Test metrics estimate performance on a held-out part of this dataset.
- Risk tiers are relative score bands derived from training predictions.
- Scenario outputs depend on the assumptions entered by the user.
- Associations and SHAP values describe patterns in the data or model; they do not prove why a customer left.

## What it does

- Checks the source data and prepares model features.
- Summarizes churn patterns with SQL and exploratory charts.
- Compares Logistic Regression and Random Forest candidates, with and without class weighting.
- Selects a candidate using cross-validation on the training data, calibrates its probabilities, and evaluates it on a held-out test split.
- Creates a PDF report, saved model, predictions, and analysis figures.
- Provides a five-tab dashboard and an optional FastAPI scoring and monitoring service.

## How the pipeline works

Run `python main.py` to load the public dataset, run the analysis, train and evaluate models, and write the project outputs.

```mermaid
flowchart TD
    A[IBM Telco churn snapshot] --> B[Validate records and engineer features]
    B --> C[SQL summaries and exploratory charts]
    B --> D[Split into training and held-out test data]
    D --> E[Compare candidates with training-only cross-validation]
    E --> F[Calibrate scores and choose a threshold from training predictions]
    D --> G[Evaluate the selected model on held-out test data]
    F --> H[Save model and customer scores]
    G --> I[Save evaluation metrics and error review]
    C --> J[Dashboard and PDF report]
    H --> J
    I --> J
    H --> K[Optional FastAPI scoring service]
```

The held-out test split is reserved for final evaluation. Cross-validation, candidate selection, calibration, and threshold tuning use the training partition.

## Dashboard

The hosted dashboard is available at [customerchurnanalysis-ten.vercel.app](https://customerchurnanalysis-ten.vercel.app/). To run a separate copy on your machine, follow the [Run locally](#run-locally) steps below.

| Tab | What you can explore |
| --- | --- |
| **Overview** | Churn distribution and comparisons across customer groups. |
| **Segment Analysis** | Current snapshot patterns by service and customer segment. |
| **Risk Customers** | Relative score bands, a training-based decision threshold, and a customer table. |
| **What-If Simulator** | An illustrative retention offer scenario using assumptions such as acceptance and retention lift. |
| **Value & Forecast** | Proxy customer value and revenue scenarios based on user-entered assumptions. |

Tenure groups are summaries of customers in the available snapshot. They are not acquisition cohorts or retention-over-time curves.

## Run locally

### Requirements

- Python 3.12 is used by the deployment container.
- Git and an internet connection for the first pipeline run; the pipeline downloads the public dataset if it is not already available.

### Run the pipeline and dashboard

Clone the repository and install its dependencies:

```bash
git clone https://github.com/arnavked/customer_churn_analysis.git
cd customer_churn_analysis
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate
```

Install the packages, run the pipeline, then start the dashboard:

```bash
python -m pip install -r requirements.txt
python main.py
python dashboard/app.py
```

To view the local copy, follow the address printed by Dash in the terminal. The hosted dashboard is also available at [customerchurnanalysis-ten.vercel.app](https://customerchurnanalysis-ten.vercel.app/).

The first pipeline run downloads the benchmark dataset and generates the files used by the dashboard. No dataset API key is needed.

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Main outputs

| File | What it contains |
| --- | --- |
| `data/processed/churn_predictions.csv` | Scored customer records. Scores for the same benchmark records used to fit the final model are in-sample; use the test and out-of-fold files to review evaluation results. |
| `data/processed/churn_oof_predictions.csv` | Training-fold predictions used for calibration, threshold selection, and relative score bands. |
| `data/processed/churn_test_predictions.csv` | Predictions and labels for the held-out test partition. |
| `reports/model_evaluation.json` | Held-out evaluation metrics and related results. |
| `reports/churn_model.pkl` | Saved model pipeline for scoring new customer records. |
| `reports/churn_report.pdf` | Summary report with analysis and model results. |
| `reports/figures/` | Generated EDA, model, and explanation charts. |

For the latest candidate comparison and evaluation details, see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

## Deploy on Vercel

The repository is configured to deploy as a **Container** project. The container runs the pipeline during its build and serves the dashboard and API.

1. Import this GitHub repository at [vercel.com/new](https://vercel.com/new).
2. Set the root directory to `./` and confirm the framework is **Container**.
3. Leave the build, install, and output fields at their defaults; the Dockerfile handles setup.
4. You can leave environment variables empty to deploy and view the dashboard.
5. Select **Deploy**. The first build takes longer because it downloads data and generates the model and reports.

No API credentials are required for the dashboard. Optional API endpoints require secrets:

- `PREDICTION_API_KEY` enables the protected `POST /predict` endpoint.
- `MONITORING_API_KEY` enables the protected outcome and monitoring endpoints.

Add optional keys in Vercel project settings; do not commit them to the repository. The Vercel container uses temporary storage for monitoring data, so that history is not durable.

See [VERCEL_DEPLOY.md](VERCEL_DEPLOY.md) for deployment details and endpoint checks. For Docker Compose, see [DEPLOYMENT.md](DEPLOYMENT.md).

## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Runs the full analysis and modeling pipeline. |
| `src/` | Data loading, validation, feature engineering, SQL, modeling, and reporting code. |
| `sql/` | SQL summary queries. |
| `dashboard/app.py` | Interactive Plotly Dash dashboard. |
| `dashboard/assets/` | Dashboard styles. |
| `churn_api/` | Optional FastAPI scoring and monitoring routes. |
| `vercel_app.py` | Connects the dashboard and API for the Vercel container. |
| `tests/` | Automated checks for project components. |
| `data/` and `reports/` | Generated dataset, predictions, model, figures, and reports. |

## Data and model notes

The project uses the IBM Telco Customer Churn snapshot: 7,043 customer records and 21 original columns. The target is the snapshot's `Churn` label (`Yes` or `No`).

Feature examples:

| Feature | Meaning |
| --- | --- |
| `tenure_group` | A band for the customer's recorded tenure. |
| `charge_ratio` | Monthly charges divided by total charges; a proxy feature, not a causal measure. |
| `service_count` | Count of selected base services and add-ons; it does not measure actual service usage. |

Model evaluation uses a stratified train/test split. Candidate models are compared with five-fold cross-validation on the training partition. The threshold is selected using relative false-negative and false-positive costs; these default costs are illustrative and are not measured business expenses.

## Current limitations

- The data is a single customer snapshot, with no signup dates or monthly history. The project cannot validate early warnings or churn forecasts over a future time window.
- Churned-customer monthly charges are a snapshot run-rate, not measured future revenue loss.
- Dashboard offer acceptance, retention lift, margin, and campaign cost are scenario inputs, not measured campaign outcomes.
- The value and revenue views use user-provided assumptions and should be read as illustrative estimates.
- SHAP explains model behavior; it does not identify customer causes.
- Vercel monitoring records use temporary container storage. Use a persistent database if monitoring history must be retained.

These limits are part of the project scope; see [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) for more detail.
