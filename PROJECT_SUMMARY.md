# Customer Churn Analysis & Retention Strategy
## Comprehensive Project Summary & Business Impact Document

---

### 1. Executive Summary & Objective

**Project Title**: Customer Churn Analysis & Retention Strategy System  
**Domain**: Telecommunications / Subscription Business (SaaS & Telecom)  
**Core Technologies**: Python (pandas, scikit-learn, SHAP), SQL (SQLite CTEs & Windowing), Plotly Dash, Matplotlib/Seaborn, FPDF2  

#### What This Project Is About
In recurring revenue businesses (telecom, subscription media, SaaS), acquiring new customers costs **5× to 7× more** than retaining existing ones. When customers churn, companies not only lose immediate recurring revenue but also fail to recoup customer acquisition costs (CAC).

This project delivers an **end-to-end analytics and machine learning solution** that:
1. **Uncovers the root causes of customer attrition** through SQL cohort analysis and exploratory data analytics.
2. **Predicts which specific customers are likely to cancel** before they leave, using a calibrated machine learning model with 5-fold cross-validation.
3. **Explains the exact reasons behind each customer's risk score** using SHAP (SHapley Additive exPlanations), eliminating the "black box" problem.
4. **Segments customers into operational risk tiers** (CRITICAL, HIGH, MEDIUM, LOW) so customer success teams can prioritize high-value accounts.
5. **Simulates the financial ROI of retention campaigns** using an interactive What-If scenario modeler to avoid costly, blanket discounts.

---

### 2. The Business Problem

Telecom companies face steep churn rates due to low switching barriers, competitor promotional pricing, and service friction. Prior to this system, the business faced three critical roadblocks:

1. **Reactive Instead of Proactive**: The company only knew a customer was leaving after they initiated cancellation—making retention expensive or impossible.
2. **Blanket, Inefficient Promotions**: Retention marketing offered untargeted discounts to broad segments, resulting in margin erosion (giving discounts to customers who had no intention of leaving).
3. **No Explainability**: Previous predictive attempts generated opaque probabilities without telling account managers *what* to fix (e.g., price sensitivity vs. tech support frustration vs. payment method friction).

---

### 3. Data Profile & Feature Engineering

* **Dataset Source**: IBM Telco Customer Churn benchmark (real industry dataset).
* **Scale**: 7,043 customer accounts across 21 original attributes.
* **Class Balance**: 5,174 retained (73.5%) vs. 1,869 churned (26.5%).

#### Feature Engineering Highlights
To improve signal quality for modeling and segmentation, 30+ engineered features were constructed:
* **`tenure_group`**: Segmented continuous tenure into 5 lifecycle cohorts: `0-6 mo (New)`, `7-12 mo (Growing)`, `13-24 mo (Maturing)`, `25-48 mo (Established)`, `49+ mo (Loyal)`.
* **`charge_ratio`** ($\frac{\text{MonthlyCharges}}{\text{TotalCharges}}$): Measures how heavily weighted current spend is relative to lifetime value. A high ratio flags new users paying peak prices who haven't yet realized product value.
* **`service_count`**: Cumulative sum of active value-add services (Online Security, Cloud Backup, Device Protection, Tech Support, Streaming). Captures product stickiness.
* **Binary & One-Hot Flags**: Encoded contractual terms, payment methods, fiber optic flags, and demographics.

---

### 4. How Each Tool & Technique Helped Solve the Problem

| Tool / Layer | Technique | How It Directly Solved the Problem |
| :--- | :--- | :--- |
| **SQL Engine (SQLite)** | Aggregations, CTEs, Cohort segmentation | **Identified where money was bleeding**: Quantified that month-to-month contracts account for **$120,847.10/month (87%)** of all churned revenue, and that the 0–6 month customer lifecycle window loses **52.9%** of subscribers. |
| **Python & pandas** | Data wrangling, handling missing values, type casting | **Prepared dirty data for production**: Cleaned blank spaces in `TotalCharges`, imputed missing spend based on tenure, and built vectorized feature extraction pipelines. |
| **scikit-learn** | Pipeline (`SimpleImputer` $\to$ `StandardScaler` $\to$ `LogisticRegression`) with `class_weight='balanced'` | **Provided early-warning alerts**: Built a cross-validated predictive engine achieving **0.8370 ROC-AUC** and **77% recall on churners**, successfully detecting 1,439 out of 1,869 churners before departure. |
| **SHAP (SHapley Additive exPlanations)** | `LinearExplainer` with feature attribution | **Solved the "Black Box" dilemma**: Handed customer success representatives the exact reasons why a customer is leaving (e.g., *Customer #7590 is high risk specifically because of high monthly charges (+$0.37 log-odds) and absence of TechSupport*). |
| **Operational Risk Tiering** | Probability threshold binning | **Prioritized CRM workflows**: Turned abstract float probabilities into clear action tiers: **CRITICAL (≥75%)**, **HIGH (50–74%)**, **MEDIUM (25–49%)**, and **LOW (<25%)**. |
| **Plotly Dash** | Interactive Web Dashboard with What-If Simulator | **Empowered executive decision-making**: Allowed marketing heads to test retention scenarios in real-time, computing the net profit gain after subtracting campaign discount costs. |
| **FPDF2** | Automated PDF Generation | **Bridged technical-to-executive communication**: Auto-generated a 6-page C-suite PDF report complete with visual artifacts, KPIs, and recommendations with a single command. |

---

### 5. Key Quantitative Findings

```
+-----------------------------------------------------------------------------------+
| METRIC SNAPSHOT                                                                   |
+-----------------------------------------------------------------------------------+
| Total Customers Analyzed          : 7,043                                         |
| Total Monthly Revenue Lost        : $139,130.85 / month                           |
| Model Cross-Validated ROC-AUC     : 0.8370 ± 0.0167                               |
| Churner Recall (Class 1)          : 77% (1,439 of 1,869 churners flagged)         |
| Highest Churn Contract            : Month-to-month (42.71% vs 2.83% for Two-Year) |
| Highest Churn Lifecycle Cohort    : 0–6 Months (52.94% churn, 47.06% retention)   |
| Highest Churn Payment Method      : Electronic Check (45.29% churn)               |
+-----------------------------------------------------------------------------------+
```

#### 1. Contract Type is the Single Strongest Determinant
* **Month-to-month contracts**: **42.71% churn rate** ($120,847.10 monthly revenue lost).
* **One-year contracts**: **11.27% churn rate** ($14,118.45 monthly revenue lost).
* **Two-year contracts**: **2.83% churn rate** ($4,165.30 monthly revenue lost).
* *Insight*: Month-to-month customers churn at **15.1× the rate** of two-year customers.

#### 2. The First 6 Months are the "Danger Zone"
* Customers in the **0–6 month cohort** experience a **52.94% churn rate** (retention is only 47.06%).
* By contrast, customers who stay past 48 months enjoy a **90.49% retention rate**.
* *Insight*: The company's onboarding experience is leaking half of all newly acquired customers before they reach habituation.

#### 3. Payment Method Friction
* Customers paying via **Electronic Check** have a **45.29% churn rate** ($84,288.75/month lost).
* Customers using automated payment methods (Bank Transfer or Credit Card) churn at only **15.2% – 16.7%**.
* *Insight*: Electronic checks require manual monthly intervention, creating recurring re-decision points where customers evaluate whether to cancel.

#### 4. Ecosystem "Stickiness"
* Customers with zero or one add-on service have over **40% churn rates**.
* Customers with 4 or more services (Tech Support, Online Security, Backup, Device Protection) have churn rates below **12%**.

---

### 6. The Business Solution: Targeted Strategies & ROI

#### Strategy 1: The "Onboarding 90-Day VIP" Campaign
* **Target**: All new customers in their first 90 days.
* **Action**: Automated proactive check-ins, onboarding guides, and free 3-month trials of `OnlineSecurity` and `TechSupport`.
* **Expected Impact**: Reducing early-stage churn from 52.9% to 40% preserves ~190 customers per cohort cycle.

#### Strategy 2: Annual Contract Migration Incentive
* **Target**: Month-to-month customers flagged in the `HIGH` and `CRITICAL` tiers.
* **Action**: Offer a 15% discount on monthly bills in exchange for signing a 12-month agreement.
* **Why this works**: Converting a month-to-month customer to a 1-year contract slashes their churn probability from ~43% to ~11%.

#### Strategy 3: Auto-Pay Adoption Credit
* **Target**: Electronic check customers.
* **Action**: Provide a one-time $10 bill credit to enroll in automatic bank transfer or credit card auto-pay.
* **Expected Impact**: Mitigates payment-friction churn by up to 25–30%.

#### Financial ROI Proof: Precision Targeting vs. Blanket Discount
Using the project's **What-If Simulator**:
* **The Costly Mistake (Blanket 10% Discount on all 3,875 Month-to-Month customers)**:
  * Monthly discount cost: $25,730.00
  * Revenue preserved (assuming 20% churn drop): $21,752.48
  * **Net Result**: **-$3,977.52 / month Loss** (unnecessary discounts to users who wouldn't churn).
* **The Precision Solution (Targeting only the 1,272 CRITICAL Risk customers)**:
  * Discount cost restricted to this high-risk group: $9,848.26
  * Churn revenue preserved: $13,674.38
  * **Net Result**: **+$3,826.12 / month Profit Saved** (**+$45,913.44 / year net bottom-line gain**).

---

### 7. How to Talk About This Project in Interviews

#### 30-Second Elevator Pitch
> *"I built an end-to-end Customer Churn Prediction and Retention Strategy system using Python, SQL, and Plotly Dash on the IBM Telco dataset. Instead of just training a standard model, I integrated SHAP explainability so account managers can see the exact drivers pushing each customer to leave. I used SQL for cohort retention analysis, which uncovered that month-to-month customers churn at 15 times the rate of two-year contract holders. Finally, I built an interactive What-If scenario simulator that demonstrated how targeting only CRITICAL-tier customers with a 10% discount creates a positive net profit of over $45,000 annually, compared to a blanket campaign which loses money."*

#### Resume Bullet Points (Ready to Copy)
* **Analyzed 7,043 customer accounts** using advanced SQL CTEs and Python to identify churn drivers, discovering a 15.1× higher churn rate in month-to-month contracts ($120K+ monthly revenue lost).
* **Engineered 30+ features** (tenure lifecycle cohorts, spend ratios, service stickiness indexes) and trained a scikit-learn Pipeline with 5-fold cross-validation, achieving an **ROC-AUC of 0.837** and **77% recall on churners**.
* **Integrated SHAP explainability** to interpret individual customer predictions, grouping accounts into 4 operational risk tiers (CRITICAL, HIGH, MEDIUM, LOW) for targeted CRM intervention.
* **Developed an interactive Plotly Dash dashboard** featuring a What-If ROI simulator that models gross revenue preserved versus discount intervention costs.
* **Automated C-suite reporting** with a Python-based PDF generation engine (FPDF2) compiling KPIs, correlation heatmaps, and retention strategies.

---

### 8. Project Repository Map

```
customer-churn-analysis/
│
├── data/
│   ├── raw/telco_churn.csv                # Raw benchmark dataset (7,043 rows)
│   ├── churn.db                           # SQLite database with customer table
│   └── processed/
│       ├── churn_clean.csv                # 51 engineered features
│       └── churn_predictions.csv          # Individual risk tiers & SHAP drivers
│
├── sql/
│   ├── 01_churn_by_contract.sql           # Contract type churn & revenue loss
│   ├── 02_churn_by_tenure_group.sql       # 5 tenure cohort breakdowns
│   ├── 03_revenue_lost.sql                # Segmented financial exposure
│   ├── 04_cohort_retention.sql            # Lifecycle cohort retention CTE
│   └── 05_payment_method_churn.sql        # Electronic vs auto-pay friction
│
├── src/
│   ├── data_loader.py                     # Data extraction and DB ingestion
│   ├── preprocessing.py                   # Feature transformation engine
│   ├── eda.py                             # 7 publication-quality charts
│   ├── sql_runner.py                      # SQL file execution wrapper
│   ├── model.py                           # Logistic regression, 5-fold CV & SHAP
│   └── report_generator.py                # 6-page C-suite PDF report generator
│
├── dashboard/
│   └── app.py                             # 4-tab interactive Plotly Dash application
│
├── reports/
│   ├── figures/                           # 9 saved PNG analytical charts
│   ├── churn_report.pdf                   # Auto-generated executive PDF
│   └── churn_model.pkl                    # Serialized trained model pipeline
│
├── main.py                                # Single-command pipeline executor
├── requirements.txt                       # Project dependencies
├── README.md                              # GitHub repository documentation
└── PROJECT_SUMMARY.md                     # Summary and business guide
```
