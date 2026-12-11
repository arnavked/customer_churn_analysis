# 📉 Customer Churn Analysis & Retention Strategy

> **Python · SQL · SHAP · Logistic Regression · Plotly Dash**

A production-style, end-to-end customer churn analysis system that goes far beyond a typical student project:

- 🔬 **SHAP explainability** — *why* each customer is at risk, not just a binary prediction
- 🏷️ **4-tier risk segmentation** — CRITICAL / HIGH / MEDIUM / LOW per customer
- 📅 **Cohort retention SQL** — month-over-month retention analysis like real SaaS companies
- 📄 **Auto-generated PDF report** — business-ready PDF with charts, KPIs & recommendations
- 🎛️ **What-If simulator** — Plotly Dash dashboard shows revenue impact of retention interventions

---

## 🗂️ Project Structure

```
customer-churn-analysis/
│
├── data/
│   ├── raw/telco_churn.csv          ← auto-downloaded
│   └── processed/
│       ├── churn_clean.csv          ← engineered features
│       └── churn_predictions.csv    ← CustomerID + ChurnProb + RiskTier + TopDriver
│
├── sql/
│   ├── 01_churn_by_contract.sql     ← contract type churn + revenue lost
│   ├── 02_churn_by_tenure_group.sql ← 5 tenure bucket analysis
│   ├── 03_revenue_lost.sql          ← revenue at risk by segment
│   ├── 04_cohort_retention.sql      ← cohort retention rates
│   └── 05_payment_method_churn.sql  ← payment method churn
│
├── src/
│   ├── data_loader.py               ← downloads CSV, loads to SQLite
│   ├── preprocessing.py             ← feature engineering
│   ├── eda.py                       ← 7 publication-quality charts
│   ├── sql_runner.py                ← runs .sql files, returns DataFrames
│   ├── model.py                     ← sklearn Pipeline + SHAP + risk tiers
│   └── report_generator.py         ← auto PDF report (fpdf2)
│
├── dashboard/
│   └── app.py                       ← 4-tab Plotly Dash dashboard
│
├── reports/
│   ├── figures/                     ← 9 saved PNG charts
│   ├── churn_report.pdf             ← auto-generated PDF
│   └── churn_model.pkl              ← saved model
│
├── main.py                          ← single entry point
└── requirements.txt
```

---

## ⚡ Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Run full pipeline (downloads data, trains model, generates PDF)
python main.py

# 3. Launch interactive dashboard
python dashboard/app.py
# → Open http://localhost:8050
```

---

## 📊 Dataset

**IBM Telco Customer Churn** (7,043 customers · 21 features)

| Feature Category | Examples |
|---|---|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaymentMethod, PaperlessBilling |
| Services | PhoneService, InternetService, StreamingTV, TechSupport |
| Charges | MonthlyCharges, TotalCharges |
| **Target** | **Churn (Yes/No)** |

---

## 🧠 Feature Engineering

| New Feature | Description |
|---|---|
| `tenure_group` | 5 buckets: 0-6mo / 7-12mo / 13-24mo / 25-48mo / 49+mo |
| `charge_ratio` | MonthlyCharges / TotalCharges — high = new high-cost customer |
| `service_count` | # of add-on services subscribed (0–9) |
| `*_bin` | Binary-encoded Partner, Dependents, PhoneService, PaperlessBilling |

---

## 🤖 Model

| Detail | Value |
|---|---|
| Algorithm | Logistic Regression (`class_weight="balanced"`) |
| Pipeline | SimpleImputer → StandardScaler → LogisticRegression |
| Validation | 5-Fold Stratified K-Fold |
| Explainability | **SHAP LinearExplainer** |

---

## 🏷️ Risk Tier System

| Tier | Churn Probability | Action |
|---|---|---|
| 🔴 CRITICAL | ≥ 75% | Immediate personal outreach |
| 🟠 HIGH | 50–74% | Targeted retention offer |
| 🟡 MEDIUM | 25–49% | Onboarding / engagement nudge |
| 🟢 LOW | < 25% | Monitor, upsell opportunity |

---

## 🎛️ Dashboard Tabs

| Tab | Content |
|---|---|
| **Overview** | Churn donut, contract bar, tenure bar, payment bar, scatter, cohort heatmap |
| **Segment Analysis** | Filterable heatmap (Contract × Payment), service add-on churn bar |
| **Risk Customers** | Tier distribution, scatter, sortable/filterable risk table |
| **What-If Simulator** | Choose segment + discount % + assumed reduction → waterfall revenue impact |

---

## 💡 Key Findings

- Month-to-month customers churn at **~3× the rate** of two-year contract customers
- Customers in **0–6 months tenure** have the highest churn — onboarding is critical
- **Electronic check** payers churn significantly more than auto-pay customers
- Customers **without add-on services** (TechSupport, OnlineSecurity) churn more
- **High monthly charges + short tenure** = highest SHAP churn drivers

---

*Built with: Python 3.11 · pandas · scikit-learn · SHAP · Plotly Dash · SQLite · fpdf2*
