"""
Customer Churn Analysis -- Auto PDF Report Generator
Generates a professional business PDF from model results and charts.
Uses Arial (Unicode TTF) to support all characters on Windows.
"""

import os
from datetime import datetime
from fpdf import FPDF, XPos, YPos

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR   = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "churn_report.pdf")

# Windows system fonts (Unicode TTF -- supports all characters)
FONT_DIR   = r"C:\Windows\Fonts"
FONT_REG   = os.path.join(FONT_DIR, "Arial.ttf")
FONT_BOLD  = os.path.join(FONT_DIR, "Arialbd.ttf")
FONT_ITALIC= os.path.join(FONT_DIR, "Ariali.ttf")

# Colors (R, G, B)
DARK_BLUE  = (30,  55,  90)
MID_BLUE   = (67, 110, 160)
ACCENT     = (220, 132,  82)
LIGHT_GREY = (245, 245, 248)
WHITE      = (255, 255, 255)
BLACK      = (30,  30,  30)


class ChurnReport(FPDF):

    def setup_fonts(self):
        """Register Unicode-capable Arial fonts."""
        self.add_font("Arial",  "",  FONT_REG)
        self.add_font("Arial",  "B", FONT_BOLD)
        self.add_font("Arial",  "I", FONT_ITALIC)

    # -- Header ---------------------------------------------------------------
    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(*DARK_BLUE)
        self.rect(0, 0, 210, 12, "F")
        self.set_text_color(*WHITE)
        self.set_font("Arial", "B", 9)
        self.set_xy(10, 3)
        self.cell(0, 6, "Customer Churn Analysis Report", align="L",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*BLACK)

    # -- Footer ---------------------------------------------------------------
    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-13)
        self.set_draw_color(*MID_BLUE)
        self.set_line_width(0.3)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_y(-11)
        self.set_font("Arial", "I", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 6,
                  f"Page {self.page_no()}  |  Generated {datetime.now().strftime('%B %d, %Y')}",
                  align="C")
        self.set_text_color(*BLACK)

    # -- Section heading ------------------------------------------------------
    def section_title(self, title: str):
        self.ln(4)
        self.set_fill_color(*MID_BLUE)
        self.set_text_color(*WHITE)
        self.set_font("Arial", "B", 12)
        self.cell(0, 9, f"  {title}", fill=True,
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*BLACK)
        self.ln(3)

    # -- KPI card row ---------------------------------------------------------
    def kpi_row(self, kpis: list):
        card_w = 57
        card_h = 22
        x_start = 14
        for i, (label, value, colour) in enumerate(kpis):
            x = x_start + i * (card_w + 5)
            self.set_xy(x, self.get_y())
            self.set_fill_color(*colour)
            self.set_text_color(*WHITE)
            self.set_font("Arial", "B", 14)
            self.cell(card_w, card_h // 2, value, fill=True, align="C",
                      new_x=XPos.RIGHT, new_y=YPos.TOP)
            self.set_xy(x, self.get_y() + card_h // 2)
            self.set_font("Arial", "", 8)
            self.cell(card_w, card_h // 2, label, fill=True, align="C",
                      new_x=XPos.RIGHT, new_y=YPos.TOP)
        self.ln(card_h + 6)
        self.set_text_color(*BLACK)

    # -- Table ----------------------------------------------------------------
    def table(self, headers: list, rows: list, col_widths: list = None):
        if col_widths is None:
            col_widths = [180 // len(headers)] * len(headers)
        self.set_fill_color(*MID_BLUE)
        self.set_text_color(*WHITE)
        self.set_font("Arial", "B", 9)
        for h, w in zip(headers, col_widths):
            self.cell(w, 8, h, border=0, fill=True, align="C")
        self.ln()
        self.set_text_color(*BLACK)
        for i, row in enumerate(rows):
            fill_color = LIGHT_GREY if i % 2 == 0 else WHITE
            self.set_fill_color(*fill_color)
            self.set_font("Arial", "", 9)
            for val, w in zip(row, col_widths):
                self.cell(w, 7, str(val), border=0, fill=True, align="C")
            self.ln()
        self.ln(4)

    # -- Inline figure --------------------------------------------------------
    def add_figure(self, path: str, caption: str = "", w: int = 170):
        if not os.path.exists(path):
            return
        self.image(path, x=None, w=w)
        if caption:
            self.set_font("Arial", "I", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 5, caption, align="C",
                      new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_text_color(*BLACK)
        self.ln(4)

    # -- Bullet list ----------------------------------------------------------
    def bullet_list(self, items: list, colour=None):
        self.set_text_color(*BLACK)
        self.set_font("Arial", "", 10)
        for item in items:
            self.multi_cell(180, 6, f"-  {item}")
            self.ln(1)
        self.ln(2)


def generate_report(metrics: dict, pred_df, sql_results: dict) -> str:
    """
    Build full PDF report.

    Parameters
    ----------
    metrics    : dict from model.run_model()
    pred_df    : predictions DataFrame
    sql_results: dict of DataFrames from sql_runner.run_all_queries()
    """
    pdf = ChurnReport(orientation="P", unit="mm", format="A4")
    pdf.setup_fonts()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(14, 14, 14)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    pdf.add_page()
    pdf.set_fill_color(*DARK_BLUE)
    pdf.rect(0, 0, 210, 297, "F")

    pdf.set_y(70)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Arial", "B", 28)
    pdf.cell(0, 14, "Customer Churn", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 14, "Analysis Report", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(*ACCENT)
    pdf.ln(8)
    pdf.set_font("Arial", "", 14)
    pdf.cell(0, 10, "Predictive Insights & Retention Strategy", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_y(200)
    pdf.set_text_color(180, 180, 200)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%B %d, %Y')}", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 8, "Tools: Python | SQL | SHAP | scikit-learn | Plotly Dash", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*BLACK)

    # =========================================================================
    # PAGE 2 -- EXECUTIVE SUMMARY
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)

    total    = len(pred_df)
    churned  = (pred_df["ActualChurn"] == "Yes").sum()
    churn_r  = f"{100 * churned / total:.1f}%"
    critical = (pred_df["RiskTier"] == "CRITICAL").sum()

    pdf.section_title("Executive Summary")
    pdf.kpi_row([
        ("Total Customers", f"{total:,}",  MID_BLUE),
        ("Churn Rate",      churn_r,       ACCENT),
        ("Critical Risk",   f"{critical:,}", (180, 60, 60)),
    ])

    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 7,
        "This report presents a data-driven analysis of customer churn across "
        "the Telco customer base. Using machine learning (Logistic Regression + "
        "SHAP explainability), SQL-based segmentation, and interactive dashboards, "
        "we identify the key drivers of churn and recommend targeted retention strategies.")
    pdf.ln(3)

    # Model performance
    pdf.section_title("Model Performance")
    roc = metrics.get("cv_roc_auc_mean", 0)
    acc = metrics.get("cv_accuracy_mean", 0)
    f1  = metrics.get("cv_f1_mean", 0)
    pdf.table(
        headers=["Metric", "Cross-Validated Score"],
        rows=[
            ["ROC-AUC (5-fold CV)",  f"{roc:.4f}"],
            ["Accuracy (5-fold CV)", f"{acc:.4f}"],
            ["F1-Score (5-fold CV)", f"{f1:.4f}"],
            ["Algorithm", "Logistic Regression (class_weight=balanced)"],
            ["Validation", "5-Fold Stratified K-Fold"],
        ],
        col_widths=[90, 90],
    )

    # Risk Tier Distribution
    pdf.section_title("Risk Tier Distribution")
    tier_counts = pred_df["RiskTier"].value_counts()
    rows = [[tier, str(tier_counts.get(tier, 0)),
             f"{100 * tier_counts.get(tier, 0) / total:.1f}%",
             {"CRITICAL": ">=75%", "HIGH": "50-74%",
              "MEDIUM": "25-49%", "LOW": "<25%"}.get(tier, "")]
            for tier in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]]
    pdf.table(
        headers=["Risk Tier", "Customers", "Share", "Probability Range"],
        rows=rows,
        col_widths=[45, 45, 45, 45],
    )

    # =========================================================================
    # PAGE 3 -- EDA CHARTS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Exploratory Data Analysis")

    for fname, caption in [
        ("01_churn_donut.png",           "Figure 1: Overall churn distribution"),
        ("02_churn_by_contract.png",     "Figure 2: Churn rate by contract type"),
        ("03_monthly_charges_violin.png","Figure 3: Monthly charges distribution by churn status"),
    ]:
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            pdf.add_figure(path, caption, w=170)

    # =========================================================================
    # PAGE 4 -- SEGMENT ANALYSIS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Segment Analysis")

    for fname, caption in [
        ("04_churn_by_tenure.png",          "Figure 4: Churn rate by tenure group"),
        ("06_cohort_retention_heatmap.png", "Figure 5: Cohort retention heatmap"),
        ("07_churn_by_payment.png",         "Figure 6: Churn rate by payment method"),
    ]:
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            pdf.add_figure(path, caption, w=170)

    # =========================================================================
    # PAGE 5 -- SHAP + CONFUSION MATRIX
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("SHAP Explainability -- Why Customers Churn")
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 7,
        "SHAP (SHapley Additive exPlanations) values show the contribution of each "
        "feature to the model's churn prediction for every individual customer. "
        "Red = pushes toward churn. Blue = reduces churn probability.")
    pdf.ln(3)

    shap_path = os.path.join(FIG_DIR, "08_shap_summary.png")
    if os.path.exists(shap_path):
        pdf.add_figure(shap_path, "Figure 7: SHAP feature importance (top 15 drivers)", w=165)

    cm_path = os.path.join(FIG_DIR, "09_confusion_matrix.png")
    if os.path.exists(cm_path):
        pdf.add_figure(cm_path, "Figure 8: Confusion Matrix (train set)", w=100)

    # =========================================================================
    # PAGE 6 -- KEY FINDINGS & RECOMMENDATIONS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Key Business Findings")
    pdf.bullet_list([
        "Month-to-month contract customers show ~3x higher churn rate than two-year contract customers.",
        "Customers in the 0-6 month tenure window have the highest churn risk -- onboarding is critical.",
        "High monthly charges are positively correlated with churn; mean charge for churners is significantly higher.",
        "Electronic check payment method is associated with the highest churn rate across all payment types.",
        "Customers without add-on services (OnlineSecurity, TechSupport) churn at a higher rate.",
        f"{(pred_df['RiskTier'] == 'CRITICAL').sum()} customers are classified as CRITICAL risk (>=75% churn probability).",
    ])

    pdf.section_title("Retention Recommendations")
    pdf.bullet_list([
        "Contract Migration Campaign: Offer 15-20% discount to month-to-month customers who upgrade to annual contracts.",
        "New User Onboarding Program: Dedicated onboarding calls and check-ins for customers in their first 90 days.",
        "High-Value Customer Retention: Proactive outreach for CRITICAL-tier customers with personalised retention offers.",
        "Payment Method Incentive: Offer 5% bill credit to customers who switch from electronic check to auto-pay.",
        "Service Bundling: Bundle OnlineSecurity + TechSupport at a discount -- reduces churn and increases ARPU.",
        "Early Warning System: Integrate churn probability scores into CRM for sales team to act on CRITICAL/HIGH tiers.",
    ], colour=DARK_BLUE)

    # SQL snapshot
    pdf.section_title("SQL Insight -- Churn by Contract Type")
    key = "01_churn_by_contract"
    if key in sql_results:
        cdf = sql_results[key]
        headers = list(cdf.columns)
        rows    = [[str(v) for v in row] for _, row in cdf.iterrows()]
        col_w   = [180 // len(headers)] * len(headers)
        pdf.table(headers, rows, col_w)

    # =========================================================================
    # OUTPUT
    # =========================================================================
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    pdf.output(REPORT_PATH)
    print(f"[report_generator] PDF saved --> {REPORT_PATH}")
    return REPORT_PATH
