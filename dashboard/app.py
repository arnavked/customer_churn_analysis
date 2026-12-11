"""
Customer Churn Analysis — Interactive Plotly Dash Dashboard
Run: python dashboard/app.py
Open: http://localhost:8050
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sqlite3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio

pio.templates.default = "plotly_dark"
from dash import Dash, dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc
from src.preprocessing import clean_and_engineer

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_predictions.csv")
RAW_PATH  = os.path.join(BASE_DIR, "data", "raw", "telco_churn.csv")
DB_PATH   = os.path.join(BASE_DIR, "data", "churn.db")
OOF_PATH  = os.path.join(BASE_DIR, "data", "processed", "churn_oof_predictions.csv")
MODEL_COMPARISON_PATH = os.path.join(BASE_DIR, "reports", "model_comparison.csv")
CHARGE_RATIO_PATH = os.path.join(BASE_DIR, "reports", "charge_ratio_ablation.csv")

# ── Load data ─────────────────────────────────────────────────────────────────
raw_df  = pd.read_csv(RAW_PATH)
raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce").fillna(0)
raw_df["service_count"] = clean_and_engineer(raw_df.copy())["service_count"]

pred_df = pd.read_csv(PRED_PATH) if os.path.exists(PRED_PATH) else pd.DataFrame()
oof_df = pd.read_csv(OOF_PATH) if os.path.exists(OOF_PATH) else pd.DataFrame()
model_comparison_df = (
    pd.read_csv(MODEL_COMPARISON_PATH)
    if os.path.exists(MODEL_COMPARISON_PATH) else pd.DataFrame()
)
charge_ratio_df = (
    pd.read_csv(CHARGE_RATIO_PATH)
    if os.path.exists(CHARGE_RATIO_PATH) else pd.DataFrame()
)

# Merge for dashboard
if not pred_df.empty:
    merged = raw_df.merge(
        pred_df[["CustomerID", "ChurnProbability", "RiskTier", "TopDriver"]],
        left_on="customerID", right_on="CustomerID", how="left"
    )
else:
    merged = raw_df.copy()
    merged["ChurnProbability"] = 0.5
    merged["RiskTier"] = "UNKNOWN"
    merged["TopDriver"] = "N/A"

# ── Colours ───────────────────────────────────────────────────────────────────
TIER_COLORS = {
    "CRITICAL": "#F07178",
    "HIGH":     "#E4A66B",
    "MEDIUM":   "#D9C17B",
    "LOW":      "#73C6A6",
    "UNKNOWN":  "#8C94A6",
}
BRAND = "#A897FF"

# ── App init ──────────────────────────────────────────────────────────────────
app = Dash(
    __name__,
    assets_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"),
    external_stylesheets=[dbc.themes.DARKLY],
    title="Customer Churn | Retention Analytics",
)

# WSGI callable used by Gunicorn and the Vercel adapter.
server = app.server

# ══════════════════════════════════════════════════════════════════════════════
# HELPER: KPI Card
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(title, value, subtitle="", tone="violet"):
    return html.Div([
        html.Div(title, className="metric-label"),
        html.Div(value, className="metric-value"),
        html.Div(subtitle, className="metric-meta"),
    ], className=f"metric-card metric-card--{tone}")


def choose_oof_threshold(false_negative_cost, false_positive_cost):
    """Tune only from labelled cross-validated training predictions."""
    if oof_df.empty or not {"ActualChurn", "ChurnProbability"}.issubset(oof_df.columns):
        return 0.5, None
    fn_cost = max(float(false_negative_cost or 0), 0.0)
    fp_cost = max(float(false_positive_cost or 0), 0.0)
    if fn_cost + fp_cost == 0:
        return 0.5, None
    actual = (oof_df["ActualChurn"] == "Yes").astype(int).to_numpy()
    probabilities = oof_df["ChurnProbability"].to_numpy(dtype=float)
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    options = []
    for threshold in candidates:
        predicted = probabilities >= threshold
        false_negatives = np.sum((actual == 1) & ~predicted)
        false_positives = np.sum((actual == 0) & predicted)
        cost = false_negatives * fn_cost + false_positives * fp_cost
        options.append((float(cost), abs(float(threshold) - 0.5), float(threshold)))
    total_cost, _, threshold = min(options)
    return threshold, total_cost


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
total       = len(raw_df)
churned     = (raw_df["Churn"] == "Yes").sum()
churn_rate  = churned / total * 100
churned_charge_run_rate = raw_df.loc[raw_df["Churn"] == "Yes", "MonthlyCharges"].sum()
critical_n  = (merged["RiskTier"] == "CRITICAL").sum() if "RiskTier" in merged else 0
avg_tenure  = raw_df["tenure"].mean()

navbar = dbc.Navbar(
    dbc.Container([
        html.Div([
            html.Div(className="brand-symbol"),
            html.Div([
                dbc.NavbarBrand("Customer Churn", className="brand-name"),
                html.Div("RETENTION ANALYTICS", className="brand-kicker"),
            ], className="brand-copy"),
        ], className="brand-lockup"),
        html.Div([
            html.Span(className="status-dot"),
            html.Span("TELCO CUSTOMER SNAPSHOT"),
        ], className="topbar-status"),
    ], fluid=True),
    className="app-navbar",
    sticky="top",
)

kpi_row = dbc.Row([
    dbc.Col(kpi_card("Total Customers", f"{total:,}", "Full dataset", "violet"), md=3),
    dbc.Col(kpi_card("Churn Rate", f"{churn_rate:.1f}%", f"{churned:,} customers left", "blue"), md=3),
    dbc.Col(kpi_card("Churned Customer Charge Run-Rate", f"${churned_charge_run_rate:,.0f}", "Snapshot monthly charges; not future loss", "rose"), md=3),
    dbc.Col(kpi_card("Top-Decile Score Band", f"{critical_n:,}", "Relative training-score band", "amber"), md=3),
], className="metrics-row g-3")

overview_tab = html.Div([
    dbc.Row([
        dbc.Col(dcc.Graph(id="donut-chart"),       md=5),
        dbc.Col(dcc.Graph(id="contract-bar"),      md=7),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col(dcc.Graph(id="tenure-bar"),        md=6),
        dbc.Col(dcc.Graph(id="payment-bar"),       md=6),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col(dcc.Graph(id="scatter-charges"),   md=8),
        dbc.Col(dcc.Graph(id="cohort-heatmap"),    md=4),
    ]),
])

segment_tab = html.Div([
    dbc.Row([
        dbc.Col([
            html.Label("Filter by Internet Service:", className="fw-bold"),
            dcc.Dropdown(
                id="filter-internet",
                options=[{"label": v, "value": v} for v in raw_df["InternetService"].unique()],
                value=None, placeholder="All services",
                clearable=True, style={"marginBottom": "12px"},
            ),
            html.Label("Filter by Senior Citizen:", className="fw-bold"),
            dcc.RadioItems(
                id="filter-senior",
                options=[{"label": " All", "value": "All"},
                         {"label": " Senior (1)", "value": 1},
                         {"label": " Non-Senior (0)", "value": 0}],
                value="All", inline=True,
                style={"marginBottom": "12px"},
            ),
        ], md=3),
        dbc.Col(dcc.Graph(id="segment-heatmap"), md=9),
    ]),
    dbc.Row([
        dbc.Col(dcc.Graph(id="service-bar"), md=12),
    ]),
])

risk_tab = html.Div([
    dbc.Row([
        dbc.Col([
            html.Label("Show Risk Tier:", className="fw-bold"),
            dcc.Checklist(
                id="tier-filter",
                options=[{"label": f"  {t}", "value": t}
                         for t in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]],
                value=["CRITICAL", "HIGH"],
                inline=True, style={"marginBottom": "12px"},
            ),
        ], md=12),
    ]),
    dbc.Alert(
        "Risk bands are score percentiles from training out-of-fold predictions. "
        "Set relative error costs to choose a decision threshold from those same "
        "training predictions; the held-out test set is not used for tuning.",
        color="secondary", className="mb-3",
    ),
    dbc.Row([
        dbc.Col([
            html.Label("False-negative cost (relative units)", className="fw-bold"),
            dbc.Input(id="false-negative-cost", type="number", min=0, step=0.5, value=1),
        ], md=3),
        dbc.Col([
            html.Label("False-positive cost (relative units)", className="fw-bold"),
            dbc.Input(id="false-positive-cost", type="number", min=0, step=0.5, value=1),
        ], md=3),
        dbc.Col(html.Div(id="decision-cost-summary", className="pt-4"), md=6),
    ], className="mb-3"),
    dbc.Row([
        dbc.Col(dcc.Graph(id="risk-distribution"), md=5),
        dbc.Col(dcc.Graph(id="risk-scatter"),      md=7),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col([
            html.H6("High-Risk Customer Table", className="fw-semibold mb-2"),
            dash_table.DataTable(
                id="risk-table",
                columns=[{"name": c, "id": c} for c in
                         ["CustomerID", "ChurnProbability", "RiskTier",
                          "TopDriver", "Contract", "tenure", "MonthlyCharges"]],
                page_size=10,
                sort_action="native",
                filter_action="native",
                style_table={"overflowX": "auto"},
                style_cell={"textAlign": "left", "padding": "10px 12px", "fontSize": "12px", "backgroundColor": "#12151D", "color": "#E7EAF2", "border": "1px solid #282D3A"},
                style_header={"backgroundColor": "#202432", "color": "#D8D0FF", "fontWeight": "600", "border": "1px solid #303544"},
                style_data_conditional=[
                    {"if": {"filter_query": '{RiskTier} = "CRITICAL"'},
                     "backgroundColor": "#301D24", "color": "#F0999E"},
                    {"if": {"filter_query": '{RiskTier} = "HIGH"'},
                     "backgroundColor": "#33291F", "color": "#F1BB7D"},
                ],
            ),
        ], md=12),
    ]),
])

whatif_tab = html.Div([
    dbc.Alert(
        "Illustrative scenario for currently active customers in the selected score segment. "
        "Acceptance and incremental retention lift are user assumptions, not measured effects.",
        color="info", className="mb-3",
    ),
    dbc.Row([
        dbc.Col([
            html.Label("Target active customer segment", className="fw-bold"),
            dcc.Dropdown(
                id="target-segment",
                options=[
                    {"label": "All active high-risk score bands", "value": "active_high_risk"},
                    {"label": "Active month-to-month, high-risk", "value": "active_month_to_month_high_risk"},
                    {"label": "Active new customers, high-risk", "value": "active_new_high_risk"},
                    {"label": "Active electronic-check, high-risk", "value": "active_echeck_high_risk"},
                ],
                value="active_high_risk",
                clearable=False,
            ),
            html.Br(),
            html.Label("Monthly charge discount for accepted offers (%)", className="fw-bold"),
            dcc.Slider(id="discount-slider", min=0, max=30, step=1, value=10,
                       marks={i: f"{i}%" for i in range(0, 31, 5)}),
            html.Br(),
            html.Label("Assumed offer acceptance rate (%)", className="fw-bold"),
            dcc.Slider(id="acceptance-slider", min=0, max=100, step=5, value=50,
                       marks={i: f"{i}%" for i in range(0, 101, 20)}),
            html.Br(),
            html.Label("Assumed incremental retention lift among accepters (%)", className="fw-bold"),
            dcc.Slider(id="retention-lift-slider", min=0, max=50, step=1, value=10,
                       marks={i: f"{i}%" for i in range(0, 51, 10)}),
            html.Br(),
            html.Label("Gross margin (%)", className="fw-bold"),
            dcc.Slider(id="whatif-margin-slider", min=0, max=100, step=5, value=40,
                       marks={i: f"{i}%" for i in range(0, 101, 20)}),
            html.Br(),
            html.Label("Scenario horizon (months)", className="fw-bold"),
            dcc.Slider(id="offer-horizon-slider", min=1, max=36, step=1, value=12,
                       marks={i: str(i) for i in [1, 6, 12, 18, 24, 30, 36]}),
            html.Br(),
            html.Label("Campaign cost per contacted customer ($)", className="fw-bold"),
            dbc.Input(id="campaign-cost-input", type="number", min=0, step=1, value=0),
        ], md=4),
        dbc.Col([
            dbc.Row([
                dbc.Col(html.Div(id="whatif-segment-size"), md=4),
                dbc.Col(html.Div(id="whatif-customers-saved"), md=4),
                dbc.Col(html.Div(id="whatif-revenue-saved"), md=4),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col(html.Div(id="whatif-campaign-cost"), md=6),
                dbc.Col(html.Div(id="whatif-roi"), md=6),
            ], className="mb-4"),
            dcc.Graph(id="whatif-chart"),
        ], md=8),
    ]),
])

value_tab = html.Div([
    dbc.Alert(
        "CLV, CAC, and revenue forecasts here are transparent scenario proxies. "
        "The snapshot has no observed lifetime, acquisition cost, or monthly history. "
        "Service breadth is only an engagement proxy.",
        color="warning", className="mb-3",
    ),
    dbc.Row([
        dbc.Col([
            html.Label("Gross margin assumption (%)", className="fw-bold"),
            dcc.Slider(id="value-margin-slider", min=0, max=100, step=5, value=40,
                       marks={i: f"{i}%" for i in range(0, 101, 20)}),
            html.Br(),
            html.Label("Expected remaining relationship (months)", className="fw-bold"),
            dcc.Slider(id="remaining-months-slider", min=1, max=72, step=1, value=24,
                       marks={i: str(i) for i in [1, 12, 24, 36, 48, 60, 72]}),
            html.Br(),
            html.Label("Customer acquisition cost assumption ($)", className="fw-bold"),
            dbc.Input(id="cac-input", type="number", min=0, step=10, value=200),
            html.Br(),
            html.Label("Monthly churn assumption for forecast (%)", className="fw-bold"),
            dcc.Slider(id="forecast-churn-slider", min=0, max=10, step=0.25, value=2,
                       marks={i: f"{i}%" for i in range(0, 11, 2)}),
        ], md=4),
        dbc.Col([
            dbc.Row([
                dbc.Col(html.Div(id="clv-card"), md=3),
                dbc.Col(html.Div(id="cac-card"), md=3),
                dbc.Col(html.Div(id="clv-cac-card"), md=3),
                dbc.Col(html.Div(id="active-mrr-card"), md=3),
            ], className="mb-3"),
            dcc.Graph(id="revenue-forecast-chart"),
        ], md=8),
    ], className="mb-4"),
    html.H5("Model and class-weight comparison (training cross-validation)"),
    dash_table.DataTable(
        id="model-comparison-table",
        columns=[{"name": c, "id": c} for c in
                 ["model_name", "class_weight", "cv_pr_auc_mean", "cv_pr_auc_std",
                  "cv_roc_auc_mean", "cv_recall_mean"]],
        data=model_comparison_df.to_dict("records"),
        page_size=8,
        sort_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "10px 12px", "fontSize": "12px", "backgroundColor": "#12151D", "color": "#E7EAF2", "border": "1px solid #282D3A"},
        style_header={"backgroundColor": "#202432", "color": "#D8D0FF", "fontWeight": "600", "border": "1px solid #303544"},
    ),
    html.Br(),
    html.H6("charge_ratio feature ablation (training cross-validation)"),
    dash_table.DataTable(
        id="charge-ratio-table",
        columns=[{"name": c, "id": c} for c in
                 ["charge_ratio_included", "cv_pr_auc_mean", "cv_pr_auc_std",
                  "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_delta_vs_included"]],
        data=charge_ratio_df.to_dict("records"),
        page_size=4,
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "10px 12px", "fontSize": "12px", "backgroundColor": "#12151D", "color": "#E7EAF2", "border": "1px solid #282D3A"},
        style_header={"backgroundColor": "#202432", "color": "#D8D0FF", "fontWeight": "600", "border": "1px solid #303544"},
    ),
    html.Br(),
    html.H5("Active customer value, risk, and service-breadth segments"),
    dash_table.DataTable(
        id="value-segment-table",
        columns=[{"name": c, "id": c} for c in
                 ["Risk score band", "Value proxy band", "Service breadth proxy",
                  "Customers", "Current MRR ($)"]],
        page_size=15,
        sort_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "10px 12px", "fontSize": "12px", "backgroundColor": "#12151D", "color": "#E7EAF2", "border": "1px solid #282D3A"},
        style_header={"backgroundColor": "#202432", "color": "#D8D0FF", "fontWeight": "600", "border": "1px solid #303544"},
    ),
])

app.layout = html.Div([
    navbar,
    dbc.Container([
        html.Header([
            html.Div([
                html.Span("RETENTION INTELLIGENCE", className="intro-eyebrow"),
                html.Span("TELCO CUSTOMER DATA", className="intro-context"),
            ], className="intro-meta"),
            html.H1(["Customer churn, ", html.Em("made actionable.")], className="page-title"),
            html.P(
                "Explore who leaves, where risk concentrates, and how retention scenarios could change the picture.",
                className="page-description",
            ),
        ], className="page-intro"),
        kpi_row,
        dbc.Tabs([
            dbc.Tab(overview_tab,  label="Overview",          tab_id="tab-overview"),
            dbc.Tab(segment_tab,   label="Segment Analysis",   tab_id="tab-segment"),
            dbc.Tab(risk_tab,      label="Risk Customers",     tab_id="tab-risk"),
            dbc.Tab(whatif_tab,    label="What-If Simulator", tab_id="tab-whatif"),
            dbc.Tab(value_tab,     label="Value & Forecast",   tab_id="tab-value"),
        ], id="tabs", active_tab="tab-overview", className="dashboard-tabs"),
        html.Footer(
            "Customer Churn Analysis · Python · SQL · SHAP · Plotly Dash",
            className="page-footer",
        ),
    ], fluid=True, className="page-shell"),
], className="app-shell")


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — OVERVIEW TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(Output("donut-chart", "figure"), Input("tabs", "active_tab"))
def update_donut(_):
    counts = raw_df["Churn"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker=dict(colors=["#4C72B0", "#DD8452"],
                    line=dict(color="white", width=3)),
        textinfo="label+percent",
        hoverinfo="label+value+percent",
    ))
    fig.update_layout(
        title="Churn Distribution",
        annotations=[dict(text=f"{churned:,}<br>Churned", x=0.5, y=0.5,
                          font_size=14, showarrow=False)],
        showlegend=False, margin=dict(t=50, b=20, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


@app.callback(Output("contract-bar", "figure"), Input("tabs", "active_tab"))
def update_contract_bar(_):
    grp = (raw_df.groupby("Contract")["Churn"]
           .apply(lambda s: (s == "Yes").mean() * 100)
           .reset_index())
    grp.columns = ["Contract", "Churn_Rate"]
    grp = grp.sort_values("Churn_Rate", ascending=False)
    fig = px.bar(grp, x="Contract", y="Churn_Rate",
                 color="Churn_Rate", color_continuous_scale="Reds",
                 text=grp["Churn_Rate"].map("{:.1f}%".format),
                 title="Churn Rate by Contract Type",
                 labels={"Churn_Rate": "Churn Rate (%)"})
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=50, b=20))
    return fig


@app.callback(Output("tenure-bar", "figure"), Input("tabs", "active_tab"))
def update_tenure_bar(_):
    bins   = [-1, 6, 12, 24, 48, float("inf")]
    labels = ["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49+mo"]
    raw_df["tg"] = pd.cut(raw_df["tenure"], bins=bins, labels=labels)
    grp = (raw_df.groupby("tg", observed=True)["Churn"]
           .apply(lambda s: (s == "Yes").mean() * 100)
           .reset_index())
    grp.columns = ["Tenure Group", "Churn Rate"]
    fig = px.bar(grp, x="Tenure Group", y="Churn Rate",
                 color="Churn Rate", color_continuous_scale="OrRd",
                 text=grp["Churn Rate"].map("{:.1f}%".format),
                 title="Churn Rate by Tenure Group",
                 labels={"Churn Rate": "Churn Rate (%)"})
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=50, b=20))
    return fig


@app.callback(Output("payment-bar", "figure"), Input("tabs", "active_tab"))
def update_payment_bar(_):
    grp = (raw_df.groupby("PaymentMethod")["Churn"]
           .apply(lambda s: (s == "Yes").mean() * 100)
           .sort_values()
           .reset_index())
    grp.columns = ["Payment Method", "Churn Rate"]
    colors = ["#C0392B" if v > 30 else "#4C72B0" for v in grp["Churn Rate"]]
    fig = px.bar(grp, x="Churn Rate", y="Payment Method",
                 orientation="h",
                 text=grp["Churn Rate"].map("{:.1f}%".format),
                 title="Churn Rate by Payment Method",
                 labels={"Churn Rate": "Churn Rate (%)"})
    fig.update_traces(marker_color=colors, textposition="outside")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=50, b=20))
    return fig


@app.callback(Output("scatter-charges", "figure"), Input("tabs", "active_tab"))
def update_scatter(_):
    sample = merged.sample(min(1000, len(merged)), random_state=42)
    fig = px.scatter(
        sample, x="tenure", y="MonthlyCharges",
        color="Churn",
        color_discrete_map={"Yes": "#C0392B", "No": "#4C72B0"},
        opacity=0.5,
        title="Tenure vs Monthly Charges (coloured by Churn)",
        labels={"tenure": "Tenure (months)", "MonthlyCharges": "Monthly Charges ($)"},
        hover_data=["Contract", "PaymentMethod"],
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=50, b=20))
    return fig


@app.callback(Output("cohort-heatmap", "figure"), Input("tabs", "active_tab"))
def update_tenure_active_share(_):
    bins   = [-1, 6, 12, 24, 48, float("inf")]
    labels = ["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49+mo"]
    raw_df["tg2"] = pd.cut(raw_df["tenure"], bins=bins, labels=labels)
    grp = raw_df.groupby("tg2", observed=True)["Churn"].apply(
        lambda s: round((s == "No").mean() * 100, 1)).reset_index()
    grp.columns = ["Tenure Band", "Currently Active %"]
    fig = px.imshow(
        [grp["Currently Active %"].values],
        x=grp["Tenure Band"].astype(str).values,
        color_continuous_scale="YlGn",
        zmin=0, zmax=100,
        text_auto=True,
        title="Currently Active Share by Tenure Band (Snapshot)",
        labels={"x": "Tenure Band", "color": "Currently Active %"},
    )
    fig.update_layout(yaxis_showticklabels=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=50, b=40))
    fig.add_annotation(
        text="Single snapshot; not month-over-month cohort retention",
        x=0.5, y=-0.22, xref="paper", yref="paper", showarrow=False,
        font={"size": 10, "color": "#666"},
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — SEGMENT TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(
    Output("segment-heatmap", "figure"),
    Input("filter-internet", "value"),
    Input("filter-senior", "value"),
)
def update_segment_heatmap(internet, senior):
    df = raw_df.copy()
    if internet:
        df = df[df["InternetService"] == internet]
    if senior != "All":
        df = df[df["SeniorCitizen"] == senior]

    pivot = df.pivot_table(
        values="Churn",
        index="Contract",
        columns="PaymentMethod",
        aggfunc=lambda s: round((s == "Yes").mean() * 100, 1),
    )
    fig = px.imshow(
        pivot, color_continuous_scale="Reds", zmin=0, zmax=60,
        text_auto=True,
        title="Churn Rate Heatmap: Contract × Payment Method",
        labels={"color": "Churn %"},
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=60, b=40))
    return fig


@app.callback(
    Output("service-bar", "figure"),
    Input("filter-internet", "value"),
    Input("filter-senior", "value"),
)
def update_service_bar(internet, senior):
    df = raw_df.copy()
    if internet:
        df = df[df["InternetService"] == internet]
    if senior != "All":
        df = df[df["SeniorCitizen"] == senior]

    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    rows = []
    for sc in service_cols:
        for val in df[sc].unique():
            sub = df[df[sc] == val]
            rate = (sub["Churn"] == "Yes").mean() * 100
            rows.append({"Service": sc, "Status": val, "Churn Rate": round(rate, 1)})
    grp = pd.DataFrame(rows)
    fig = px.bar(grp, x="Service", y="Churn Rate", color="Status",
                 barmode="group", title="Churn Rate by Base and Add-on Service Fields",
                 labels={"Churn Rate": "Churn Rate (%)"},
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=60, b=40))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — RISK TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(
    Output("risk-distribution", "figure"),
    Output("risk-scatter", "figure"),
    Output("risk-table", "data"),
    Output("decision-cost-summary", "children"),
    Input("tier-filter", "value"),
    Input("false-negative-cost", "value"),
    Input("false-positive-cost", "value"),
)
def update_risk(tiers, false_negative_cost, false_positive_cost):
    threshold, total_cost = choose_oof_threshold(
        false_negative_cost, false_positive_cost
    )
    if false_negative_cost is None or false_positive_cost is None:
        cost_summary = "Enter both relative costs to calculate a threshold."
    elif float(false_negative_cost or 0) + float(false_positive_cost or 0) == 0:
        cost_summary = "At least one error cost must be greater than zero."
    elif total_cost is None:
        cost_summary = "Run the pipeline to generate training OOF predictions for threshold tuning."
    else:
        cost_summary = (
            f"OOF cost-minimizing threshold: {threshold:.3f} "
            f"(weighted training OOF error cost: {total_cost:,.1f} units)."
        )
    if pred_df.empty:
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="Run python main.py first to generate predictions",
                                  showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return empty_fig, empty_fig, [], cost_summary

    filtered = merged[merged["RiskTier"].isin(tiers)]

    # Donut by tier
    tier_counts = merged["RiskTier"].value_counts().reset_index()
    tier_counts.columns = ["RiskTier", "Count"]
    fig_dist = px.pie(
        tier_counts, names="RiskTier", values="Count",
        color="RiskTier", hole=0.5,
        color_discrete_map=TIER_COLORS,
        title="Customer Risk Tier Distribution",
    )
    fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=50, b=20))

    # Scatter: churn probability vs monthly charge
    fig_scatter = px.scatter(
        filtered.sample(min(500, len(filtered)), random_state=42),
        x="MonthlyCharges", y="ChurnProbability",
        color="RiskTier", color_discrete_map=TIER_COLORS,
        opacity=0.6, size_max=8,
        hover_data=["customerID", "Contract", "tenure"],
        title="Churn Probability vs Monthly Charges",
        labels={"ChurnProbability": "Churn Probability",
                "MonthlyCharges": "Monthly Charges ($)"},
    )
    fig_scatter.add_hline(y=threshold, line_dash="dash", line_color="grey",
                          annotation_text=f"Cost-based threshold ({threshold:.2f})")
    fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=60, b=20))

    # Table data
    table_cols = ["CustomerID", "ChurnProbability", "RiskTier",
                  "TopDriver", "Contract", "tenure", "MonthlyCharges"]
    table_df = filtered[table_cols].head(100).round(4)
    return fig_dist, fig_scatter, table_df.to_dict("records"), cost_summary


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — WHAT-IF TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(
    Output("whatif-segment-size", "children"),
    Output("whatif-customers-saved", "children"),
    Output("whatif-revenue-saved", "children"),
    Output("whatif-campaign-cost", "children"),
    Output("whatif-roi", "children"),
    Output("whatif-chart", "figure"),
    Input("discount-slider", "value"),
    Input("target-segment", "value"),
    Input("acceptance-slider", "value"),
    Input("retention-lift-slider", "value"),
    Input("whatif-margin-slider", "value"),
    Input("offer-horizon-slider", "value"),
    Input("campaign-cost-input", "value"),
)
def update_whatif(discount_pct, segment, acceptance_pct, lift_pct,
                  margin_pct, horizon, campaign_cost_per_contact):
    eligible = merged[merged["Churn"].eq("No")].copy()
    eligible = eligible[eligible["RiskTier"].isin(["CRITICAL", "HIGH"])]
    if segment == "active_month_to_month_high_risk":
        eligible = eligible[eligible["Contract"] == "Month-to-month"]
    elif segment == "active_new_high_risk":
        eligible = eligible[eligible["tenure"] <= 6]
    elif segment == "active_echeck_high_risk":
        eligible = eligible[eligible["PaymentMethod"] == "Electronic check"]

    eligible_count = len(eligible)
    average_charge = float(eligible["MonthlyCharges"].mean()) if eligible_count else 0.0
    accepted_offers = eligible_count * float(acceptance_pct or 0) / 100
    expected_saved = accepted_offers * float(lift_pct or 0) / 100
    gross_profit_saved = (
        expected_saved * average_charge * float(margin_pct or 0) / 100
        * int(horizon or 1)
    )
    discount_cost = (
        accepted_offers * average_charge * float(discount_pct or 0) / 100
        * int(horizon or 1)
    )
    outreach_cost = eligible_count * max(float(campaign_cost_per_contact or 0), 0)
    total_campaign_cost = discount_cost + outreach_cost
    net_benefit = gross_profit_saved - total_campaign_cost
    roi = net_benefit / total_campaign_cost if total_campaign_cost > 0 else None

    def mini_card(title, value, color=BRAND):
        return html.Div([
            html.Div(title, className="mini-metric-label"),
            html.Div(value, className="mini-metric-value"),
        ], className="mini-metric-card")

    card_size = mini_card("Active high-risk customers contacted", f"{eligible_count:,}")
    card_saved = mini_card(
        "Expected incremental retained customers",
        f"{expected_saved:,.1f}",
        "#27AE60",
    )
    card_profit = mini_card(
        "Expected retained gross profit",
        f"${gross_profit_saved:,.0f}",
        "#27AE60",
    )
    card_cost = mini_card("Discount + campaign cost", f"${total_campaign_cost:,.0f}", "#C0392B")
    card_roi = mini_card(
        "Scenario retention ROI",
        f"{roi:.1%}" if roi is not None else "N/A",
        "#27AE60" if roi is not None and roi >= 0 else "#C0392B",
    )

    fig = go.Figure(go.Waterfall(
        name="Scenario value",
        orientation="v",
        measure=["relative", "relative", "relative", "total"],
        x=["Incremental retained gross profit", "Accepted-offer discount cost",
           "Campaign contact cost", "Net scenario benefit"],
        y=[gross_profit_saved, -discount_cost, -outreach_cost, 0],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        decreasing={"marker": {"color": "#C0392B"}},
        increasing={"marker": {"color": "#27AE60"}},
        totals={"marker": {"color": BRAND}},
        text=[
            f"${gross_profit_saved:,.0f}", f"-${discount_cost:,.0f}",
            f"-${outreach_cost:,.0f}", f"${net_benefit:,.0f}",
        ],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Illustrative {int(horizon or 1)}-month scenario: {segment}",
        yaxis_title="Scenario gross-profit impact ($)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=60, b=40),
        waterfallgap=0.4,
    )
    return card_size, card_saved, card_profit, card_cost, card_roi, fig


@app.callback(
    Output("clv-card", "children"),
    Output("cac-card", "children"),
    Output("clv-cac-card", "children"),
    Output("active-mrr-card", "children"),
    Output("revenue-forecast-chart", "figure"),
    Output("value-segment-table", "data"),
    Input("value-margin-slider", "value"),
    Input("remaining-months-slider", "value"),
    Input("cac-input", "value"),
    Input("forecast-churn-slider", "value"),
)
def update_value_forecast(margin_pct, remaining_months, cac, monthly_churn_pct):
    active = merged[merged["Churn"].eq("No")].copy()

    def mini_card(title, value, color=BRAND):
        return html.Div([
            html.Div(title, className="mini-metric-label"),
            html.Div(value, className="mini-metric-value"),
        ], className="mini-metric-card")

    if active.empty:
        empty = go.Figure()
        empty.add_annotation(
            text="No active customer records are available for this scenario.",
            showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
        )
        return mini_card("Proxy CLV per active customer", "N/A"), mini_card(
            "CAC assumption", "N/A"
        ), mini_card("Proxy CLV / CAC", "N/A"), mini_card(
            "Current active MRR", "N/A"
        ), empty, []

    margin = float(margin_pct or 0) / 100
    months = int(remaining_months or 1)
    cac_value = max(float(cac or 0), 0)
    active["clv_proxy"] = active["MonthlyCharges"] * margin * months
    average_clv = float(active["clv_proxy"].mean())
    current_mrr = float(active["MonthlyCharges"].sum())
    ratio = average_clv / cac_value if cac_value > 0 else None

    def tier_by_tercile(values):
        if len(values) < 3:
            return pd.Series(["Medium"] * len(values), index=values.index)
        return pd.qcut(
            values.rank(method="first"), q=3,
            labels=["Low", "Medium", "High"],
        ).astype(str)

    active["Value proxy band"] = tier_by_tercile(active["clv_proxy"])
    active["Service breadth proxy"] = tier_by_tercile(active["service_count"])
    if "RiskTier" not in active:
        active["RiskTier"] = "UNKNOWN"
    segments = (
        active.groupby(
            ["RiskTier", "Value proxy band", "Service breadth proxy"],
            observed=True,
        )
        .agg(Customers=("customerID", "count"),
             Current_MRR=("MonthlyCharges", "sum"))
        .reset_index()
        .rename(columns={
            "RiskTier": "Risk score band",
            "Current_MRR": "Current MRR ($)",
        })
    )
    segments["Current MRR ($)"] = segments["Current MRR ($)"].round(2)
    segments = segments.rename(columns={"RiskTier": "Risk score band"})

    base_rate = min(max(float(monthly_churn_pct or 0) / 100, 0), 0.99)
    rates = {
        "Lower attrition assumption": max(base_rate - 0.01, 0),
        "User attrition assumption": base_rate,
        "Higher attrition assumption": min(base_rate + 0.01, 0.99),
    }
    forecast = go.Figure()
    month_axis = np.arange(0, 13)
    for name, rate in rates.items():
        forecast.add_scatter(
            x=month_axis,
            y=current_mrr * np.power(1 - rate, month_axis),
            mode="lines+markers",
            name=f"{name} ({rate:.1%}/mo)",
        )
    forecast.update_layout(
        title="Active monthly charges under assumed monthly attrition",
        xaxis_title="Months from snapshot",
        yaxis_title="Projected monthly charges ($)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend_title="Scenario",
    )
    forecast.add_annotation(
        text="Assumption-based projection; snapshot churn labels are not monthly churn rates.",
        x=0.5, y=-0.25, xref="paper", yref="paper", showarrow=False,
        font={"size": 10, "color": "#666"},
    )
    return (
        mini_card("Proxy CLV per active customer", f"${average_clv:,.0f}"),
        mini_card("CAC assumption", f"${cac_value:,.0f}"),
        mini_card("Proxy CLV / CAC", f"{ratio:.2f}×" if ratio is not None else "N/A"),
        mini_card("Current active MRR", f"${current_mrr:,.0f}"),
        forecast,
        segments.to_dict("records"),
    )


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n  Customer Churn Dashboard")
    print("  Open http://localhost:8050 in your browser\n")
    debug = os.getenv("DASH_DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
    host = os.getenv("DASH_HOST", "127.0.0.1")
    port = int(os.getenv("DASH_PORT", "8050"))
    app.run(debug=debug, host=host, port=port)

