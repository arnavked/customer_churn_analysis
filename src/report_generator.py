"""
Customer Churn Analysis -- Auto PDF Report Generator
Generates a professional business PDF from model results and charts.
Uses the DejaVu Sans fonts bundled with Matplotlib on every supported platform.
"""

import os
from datetime import datetime
import matplotlib
from fpdf import FPDF, XPos, YPos

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR   = os.path.join(BASE_DIR, "reports", "figures")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "churn_report.pdf")

# Matplotlib ships these Unicode-capable fonts on Windows, macOS, and Linux.
FONT_FAMILY = "DejaVu"
FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
FONT_REG = os.path.join(FONT_DIR, "DejaVuSans.ttf")
FONT_BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
FONT_ITALIC = os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf")

# Colors (R, G, B)
DARK_BLUE  = (30,  55,  90)
MID_BLUE   = (67, 110, 160)
ACCENT     = (220, 132,  82)
LIGHT_GREY = (245, 245, 248)
WHITE      = (255, 255, 255)
BLACK      = (30,  30,  30)


class ChurnReport(FPDF):

    def setup_fonts(self):
        """Register Matplotlib's portable Unicode-capable DejaVu Sans fonts."""
        missing = [path for path in (FONT_REG, FONT_BOLD, FONT_ITALIC)
                   if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"Required report font files are missing: {missing}")
        self.add_font(FONT_FAMILY, "", FONT_REG)
        self.add_font(FONT_FAMILY, "B", FONT_BOLD)
        self.add_font(FONT_FAMILY, "I", FONT_ITALIC)

    # -- Header ---------------------------------------------------------------
    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(*DARK_BLUE)
        self.rect(0, 0, 210, 12, "F")
        self.set_text_color(*WHITE)
        self.set_font("DejaVu", "B", 9)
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
        self.set_font("DejaVu", "I", 8)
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
        self.set_font("DejaVu", "B", 12)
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
            self.set_font("DejaVu", "B", 14)
            self.cell(card_w, card_h // 2, value, fill=True, align="C",
                      new_x=XPos.RIGHT, new_y=YPos.TOP)
            self.set_xy(x, self.get_y() + card_h // 2)
            self.set_font("DejaVu", "", 8)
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
        self.set_font("DejaVu", "B", 9)
        for h, w in zip(headers, col_widths):
            self.cell(w, 8, h, border=0, fill=True, align="C")
        self.ln()
        self.set_text_color(*BLACK)
        for i, row in enumerate(rows):
            fill_color = LIGHT_GREY if i % 2 == 0 else WHITE
            self.set_fill_color(*fill_color)
            self.set_font("DejaVu", "", 9)
            for val, w in zip(row, col_widths):
                self.cell(w, 7, str(val), border=0, fill=True, align="C")
            self.ln()
        self.ln(4)

    # -- Inline figure --------------------------------------------------------
    def add_figure(self, path: str, caption: str = "", w: int = 170):
        if not os.path.exists(path):
            return
        self.set_x(self.l_margin)
        self.image(path, x=self.l_margin, w=w)
        if caption:
            self.set_font("DejaVu", "I", 8)
            self.set_text_color(100, 100, 100)
            self.cell(0, 5, caption, align="C",
                      new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_text_color(*BLACK)
        self.ln(4)

    # -- Bullet list ----------------------------------------------------------
    def bullet_list(self, items: list, colour=None):
        self.set_text_color(*BLACK)
        self.set_font("DejaVu", "", 10)
        for item in items:
            self.multi_cell(180, 6, f"-  {item}")
            self.ln(1)
        self.ln(2)


def generate_report(metrics: dict, pred_df, sql_results: dict, raw_df) -> str:
    """
    Build full PDF report.

    Parameters
    ----------
    metrics    : dict from model.run_model()
    pred_df    : scoring predictions DataFrame (does not contain the target)
    sql_results: dict of DataFrames from sql_runner.run_all_queries()
    raw_df     : source records, used only for historical dataset KPIs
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
    pdf.set_font("DejaVu", "B", 28)
    pdf.cell(0, 14, "Customer Churn", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 14, "Analysis Report", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(*ACCENT)
    pdf.ln(8)
    pdf.set_font("DejaVu", "", 14)
    pdf.cell(0, 10, "Churn Classification & Retention Ideas", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_y(200)
    pdf.set_text_color(180, 180, 200)
    pdf.set_font("DejaVu", "", 10)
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

    total    = len(raw_df)
    churned  = (raw_df["Churn"] == "Yes").sum()
    churn_r  = f"{100 * churned / total:.1f}%"
    critical = (pred_df["RiskTier"] == "CRITICAL").sum()

    pdf.section_title("Executive Summary")
    pdf.kpi_row([
        ("Total Customers", f"{total:,}",  MID_BLUE),
        ("Churn Rate",      churn_r,       ACCENT),
        ("Top-Decile Score Band", f"{critical:,}", (180, 60, 60)),
    ])

    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(0, 7,
        "This report summarizes churn labels in the IBM Telco single-snapshot benchmark, "
        "compares candidate classifiers, calibrates the selected model, and evaluates it "
        "on a held-out test split. It also explains "
        "the model's scores with SHAP. The dataset has no event dates, so this evaluation "
        "does not establish advance warning. Segment patterns and retention ideas are "
        "observational hypotheses, not measured intervention effects.")
    pdf.ln(3)

    # Model performance: cross-validation is on the training partition; test
    # metrics use the untouched 20% hold-out split.
    pdf.section_title("Model Performance")
    performance_rows = [
        ["Accuracy", f"{metrics['test_accuracy']:.4f}"],
        ["Precision", f"{metrics['test_precision']:.4f}"],
        ["Recall", f"{metrics['test_recall']:.4f}"],
        ["F1", f"{metrics['test_f1']:.4f}"],
        ["ROC-AUC", f"{metrics['test_roc_auc']:.4f}"],
        ["PR-AUC", f"{metrics['test_pr_auc']:.4f}"],
        ["Brier score", f"{metrics['test_brier']:.4f}"],
        ["Decision threshold", f"{metrics['decision_threshold']:.3f} (chosen on training OOF)"],
    ]
    pdf.table(
        headers=["Held-out test metric", "Value"],
        rows=performance_rows,
        col_widths=[75, 105],
    )
    pdf.set_font("DejaVu", "", 9)
    pdf.multi_cell(
        0, 5,
        f"Selected candidate: {metrics['selected_model']} "
        f"(class weight: {metrics['selected_class_weight']}). "
        f"Threshold costs use {metrics['false_negative_cost']:g} normalized units "
        f"per missed churn and {metrics['false_positive_cost']:g} per false alarm; "
        "replace these defaults with measured business costs before operational use.",
    )

    pdf.section_title("Candidate Model Comparison (Training CV)")
    comparison_rows = [
        [
            row["model_name"],
            row["class_weight"] or "none",
            f"{row['cv_pr_auc_mean']:.4f} ± {row['cv_pr_auc_std']:.3f}",
            f"{row['cv_roc_auc_mean']:.4f}",
        ]
        for row in metrics["model_comparison"]
    ]
    pdf.table(
        headers=["Model", "Class weight", "PR-AUC", "ROC-AUC"],
        rows=comparison_rows,
        col_widths=[50, 35, 55, 40],
    )
    fp = metrics["test_confusion_matrix"][0][1]
    fn = metrics["test_confusion_matrix"][1][0]
    pdf.set_font("DejaVu", "", 9)
    pdf.multi_cell(
        0, 5,
        f"Held-out errors: {fp} false positives and {fn} false negatives. "
        "The row-level review file is data/processed/churn_test_errors.csv.",
    )

    # =========================================================================
    # PAGE 3 -- EDA CHARTS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Exploratory Data Analysis")

    for fname, caption, width in [
        ("01_churn_donut.png",            "Figure 1: Overall churn distribution", 95),
        ("02_churn_by_contract.png",      "Figure 2: Churn rate by contract type", 115),
        ("03_monthly_charges_violin.png", "Figure 3: Monthly charges by churn status", 115),
    ]:
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            pdf.add_figure(path, caption, w=width)

    # =========================================================================
    # PAGE 4 -- SEGMENT ANALYSIS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Segment Analysis")

    for fname, caption in [
        ("04_churn_by_tenure.png", "Figure 4: Churn rate by tenure group"),
        ("06_tenure_active_share.png", "Figure 5: Current active share by tenure band (snapshot)"),
        ("07_churn_by_payment.png", "Figure 6: Churn rate by payment method"),
    ]:
        path = os.path.join(FIG_DIR, fname)
        if os.path.exists(path):
            pdf.add_figure(path, caption, w=140)

    # =========================================================================
    # PAGE 5 -- SHAP + CONFUSION MATRIX
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("SHAP -- Factors Affecting Model Scores")
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(0, 7,
        "SHAP (SHapley Additive exPlanations) values show how each feature moved the "
        "selected base classifier's score for a row in this benchmark, before sigmoid "
        "probability calibration. These attributions explain the model; they do not "
        "establish causes of customer behavior. "
        "Red pushes the score toward churn; blue pushes it away.")
    pdf.ln(3)

    shap_path = os.path.join(FIG_DIR, "08_shap_summary.png")
    if os.path.exists(shap_path):
        pdf.add_figure(shap_path, "Figure 7: SHAP feature importance (top 15 drivers)", w=165)

    cm_path = os.path.join(FIG_DIR, "09_confusion_matrix.png")
    if os.path.exists(cm_path):
        pdf.add_figure(cm_path, "Figure 8: Confusion Matrix (held-out test set)", w=100)
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Probability Calibration")
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(
        0, 7,
        "The selected model uses sigmoid calibration fitted on training folds. "
        "This plot compares predicted churn probabilities with observed churn "
        "fractions on the untouched held-out test split. The Brier score summarizes "
        "probability error; prospective calibration may differ on future customer data.",
    )
    calibration_path = os.path.join(FIG_DIR, "10_calibration_curve.png")
    if os.path.exists(calibration_path):
        pdf.add_figure(
            calibration_path,
            f"Figure 9: Held-out probability calibration (Brier {metrics['test_brier']:.3f})",
            w=145,
        )

    # =========================================================================
    # PAGE 6 -- KEY FINDINGS & RECOMMENDATIONS
    # =========================================================================
    pdf.add_page()
    pdf.set_y(16)
    pdf.section_title("Benchmark Associations")
    pdf.bullet_list([
        "Month-to-month customers have a 42.7% churn-label rate versus 2.8% for two-year customers in this snapshot (about 15x). This is an association, not a contract effect.",
        "The 0-6 month tenure band has the highest churn-label rate; the dataset does not show when those customers were acquired.",
        "Higher monthly charges are associated with churn labels in this benchmark.",
        "Electronic check customers have the highest churn-label rate among payment methods.",
        "Customers without OnlineSecurity or TechSupport have higher churn-label rates in this snapshot.",
        f"{(pred_df['RiskTier'] == 'CRITICAL').sum()} benchmark records fall in the top score decile (relative training OOF band, not a fixed probability cutoff).",
    ])

    pdf.section_title("Candidate Retention Experiments")
    pdf.bullet_list([
        "Test a contract-migration offer for month-to-month customers and measure incremental retention against a control group.",
        "Evaluate onboarding check-ins for new customers with a controlled pilot.",
        "Treat risk-tier outreach as a pilot idea only; prospectively validate calibrated scores and measure intervention lift before prioritizing customers.",
        "Test an auto-pay incentive for electronic-check customers and include the credit cost in the evaluation.",
        "Test whether bundling OnlineSecurity and TechSupport changes retention and gross margin.",
        "Do not use this snapshot as an early-warning CRM feed; dated customer histories and forward validation are required first.",
    ], colour=DARK_BLUE)

    # SQL snapshot
    pdf.section_title("SQL Insight -- Churn by Contract Type")
    key = "01_churn_by_contract"
    if key in sql_results:
        cdf = sql_results[key]
        headers = ["Contract", "Customers", "Churned", "Churn %", "Churn charges / mo"]
        rows = [
            [
                str(row["Contract"]),
                f"{int(row['total_customers']):,}",
                f"{int(row['churned']):,}",
                f"{row['churn_rate_pct']:.1f}%",
                f"${row['churned_customer_monthly_charge_run_rate']:,.0f}",
            ]
            for _, row in cdf.iterrows()
        ]
        pdf.table(headers, rows, [42, 34, 30, 34, 40])

    # =========================================================================
    # OUTPUT
    # =========================================================================
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    pdf.output(REPORT_PATH)
    print(f"[report_generator] PDF saved --> {REPORT_PATH}")
    return REPORT_PATH
