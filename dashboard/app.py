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
from dash import Dash, dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_PATH = os.path.join(BASE_DIR, "data", "processed", "churn_predictions.csv")
RAW_PATH  = os.path.join(BASE_DIR, "data", "raw", "telco_churn.csv")
DB_PATH   = os.path.join(BASE_DIR, "data", "churn.db")

# ── Load data ─────────────────────────────────────────────────────────────────
raw_df  = pd.read_csv(RAW_PATH)
raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce").fillna(0)

pred_df = pd.read_csv(PRED_PATH) if os.path.exists(PRED_PATH) else pd.DataFrame()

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
    "CRITICAL": "#C0392B",
    "HIGH":     "#E67E22",
    "MEDIUM":   "#F1C40F",
    "LOW":      "#27AE60",
    "UNKNOWN":  "#95A5A6",
}
BRAND = "#1E376A"

# ── App init ──────────────────────────────────────────────────────────────────
app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Churn Analytics Dashboard",
)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER: KPI Card
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(title, value, subtitle="", color=BRAND, icon="📊"):
    return dbc.Card(
        dbc.CardBody([
            html.Div(icon, style={"fontSize": "28px", "marginBottom": "4px"}),
            html.H3(value, style={"fontWeight": "700", "color": color, "margin": "0"}),
            html.P(title, style={"fontWeight": "600", "margin": "2px 0",
                                  "color": "#555", "fontSize": "13px"}),
            html.Small(subtitle, style={"color": "#888"}),
        ]),
        className="shadow-sm text-center",
        style={"borderTop": f"4px solid {color}", "borderRadius": "8px"},
    )


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
total       = len(raw_df)
churned     = (raw_df["Churn"] == "Yes").sum()
churn_rate  = churned / total * 100
rev_lost    = raw_df.loc[raw_df["Churn"] == "Yes", "MonthlyCharges"].sum()
critical_n  = (merged["RiskTier"] == "CRITICAL").sum() if "RiskTier" in merged else 0
avg_tenure  = raw_df["tenure"].mean()

navbar = dbc.Navbar(
    dbc.Container([
        html.Span("📉", style={"fontSize": "24px", "marginRight": "10px"}),
        dbc.NavbarBrand("Customer Churn Analytics", style={"fontWeight": "700", "fontSize": "20px"}),
        dbc.Nav([
            dbc.NavItem(dbc.NavLink("Overview", href="#overview")),
            dbc.NavItem(dbc.NavLink("Segments", href="#segments")),
            dbc.NavItem(dbc.NavLink("Risk Customers", href="#risk")),
            dbc.NavItem(dbc.NavLink("What-If Simulator", href="#whatif")),
        ], className="ms-auto", navbar=True),
    ], fluid=True),
    color=BRAND, dark=True, sticky="top",
    style={"boxShadow": "0 2px 8px rgba(0,0,0,0.25)"},
)

kpi_row = dbc.Row([
    dbc.Col(kpi_card("Total Customers",  f"{total:,}",         "Full dataset",                  BRAND,    "👥"), md=3),
    dbc.Col(kpi_card("Churn Rate",       f"{churn_rate:.1f}%", f"{churned:,} customers left",   "#E67E22","📤"), md=3),
    dbc.Col(kpi_card("Monthly Rev Lost", f"${rev_lost:,.0f}",  "From churned customers",         "#C0392B","💸"), md=3),
    dbc.Col(kpi_card("Critical Risk",    f"{critical_n:,}",    ">75% churn probability",         "#C0392B","🚨"), md=3),
], className="mb-4 g-3")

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
                style_cell={"textAlign": "left", "padding": "8px", "fontSize": "12px"},
                style_header={"backgroundColor": BRAND, "color": "white", "fontWeight": "bold"},
                style_data_conditional=[
                    {"if": {"filter_query": '{RiskTier} = "CRITICAL"'},
                     "backgroundColor": "#fdecea", "color": "#C0392B"},
                    {"if": {"filter_query": '{RiskTier} = "HIGH"'},
                     "backgroundColor": "#fef3e2", "color": "#E67E22"},
                ],
            ),
        ], md=12),
    ]),
])

whatif_tab = html.Div([
    dbc.Alert(
        "💡 Adjust the sliders to simulate the business impact of a retention intervention.",
        color="info", className="mb-3",
    ),
    dbc.Row([
        dbc.Col([
            html.Label("📉 Monthly Charge Discount (%)", className="fw-bold"),
            dcc.Slider(id="discount-slider", min=0, max=30, step=1, value=10,
                       marks={i: f"{i}%" for i in range(0, 31, 5)}),
            html.Br(),
            html.Label("🎯 Target Segment", className="fw-bold"),
            dcc.Dropdown(
                id="target-segment",
                options=[
                    {"label": "Month-to-month contracts", "value": "Month-to-month"},
                    {"label": "New customers (0-6 months)", "value": "new"},
                    {"label": "High monthly charges (>$70)", "value": "high_charge"},
                    {"label": "Electronic check payers", "value": "Electronic check"},
                ],
                value="Month-to-month",
                clearable=False,
            ),
            html.Br(),
            html.Label("📊 Assumed Churn Reduction (%)", className="fw-bold"),
            dcc.Slider(id="reduction-slider", min=5, max=50, step=5, value=20,
                       marks={i: f"{i}%" for i in range(5, 51, 5)}),
        ], md=4),
        dbc.Col([
            dbc.Row([
                dbc.Col(html.Div(id="whatif-segment-size"),  md=4),
                dbc.Col(html.Div(id="whatif-customers-saved"), md=4),
                dbc.Col(html.Div(id="whatif-revenue-saved"),  md=4),
            ], className="mb-4"),
            dcc.Graph(id="whatif-chart"),
        ], md=8),
    ]),
])

app.layout = html.Div([
    navbar,
    dbc.Container([
        html.Br(),
        kpi_row,
        dbc.Tabs([
            dbc.Tab(overview_tab,  label="📊 Overview",          tab_id="tab-overview"),
            dbc.Tab(segment_tab,   label="🔬 Segment Analysis",   tab_id="tab-segment"),
            dbc.Tab(risk_tab,      label="🚨 Risk Customers",     tab_id="tab-risk"),
            dbc.Tab(whatif_tab,    label="🎛️ What-If Simulator", tab_id="tab-whatif"),
        ], id="tabs", active_tab="tab-overview"),
        html.Br(),
        html.Footer(
            "Customer Churn Analysis | Python · SQL · SHAP · Plotly Dash",
            style={"textAlign": "center", "color": "#888", "fontSize": "12px", "padding": "20px"},
        ),
    ], fluid=True),
])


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
        paper_bgcolor="white",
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
    fig.update_layout(coloraxis_showscale=False, paper_bgcolor="white",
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
    fig.update_layout(coloraxis_showscale=False, paper_bgcolor="white",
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
    fig.update_layout(paper_bgcolor="white", margin=dict(t=50, b=20))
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
    fig.update_layout(paper_bgcolor="white", margin=dict(t=50, b=20))
    return fig


@app.callback(Output("cohort-heatmap", "figure"), Input("tabs", "active_tab"))
def update_cohort_heatmap(_):
    bins   = [-1, 6, 12, 24, 48, float("inf")]
    labels = ["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49+mo"]
    raw_df["tg2"] = pd.cut(raw_df["tenure"], bins=bins, labels=labels)
    grp = raw_df.groupby("tg2", observed=True)["Churn"].apply(
        lambda s: round((s == "No").mean() * 100, 1)).reset_index()
    grp.columns = ["Cohort", "Retention %"]
    fig = px.imshow(
        [grp["Retention %"].values],
        x=grp["Cohort"].astype(str).values,
        color_continuous_scale="YlGn",
        zmin=0, zmax=100,
        text_auto=True,
        title="Cohort Retention %",
        labels={"x": "Tenure Cohort", "color": "Retention %"},
    )
    fig.update_layout(yaxis_showticklabels=False, paper_bgcolor="white",
                      margin=dict(t=50, b=40))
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
    fig.update_layout(paper_bgcolor="white", margin=dict(t=60, b=40))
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
                 barmode="group", title="Churn Rate by Service Add-on",
                 labels={"Churn Rate": "Churn Rate (%)"},
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(paper_bgcolor="white", margin=dict(t=60, b=40))
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — RISK TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(
    Output("risk-distribution", "figure"),
    Output("risk-scatter", "figure"),
    Output("risk-table", "data"),
    Input("tier-filter", "value"),
)
def update_risk(tiers):
    if pred_df.empty:
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="Run python main.py first to generate predictions",
                                  showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
        return empty_fig, empty_fig, []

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
    fig_dist.update_layout(paper_bgcolor="white", margin=dict(t=50, b=20))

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
    fig_scatter.add_hline(y=0.5, line_dash="dash", line_color="grey",
                          annotation_text="Decision boundary (50%)")
    fig_scatter.update_layout(paper_bgcolor="white", margin=dict(t=60, b=20))

    # Table data
    table_cols = ["CustomerID", "ChurnProbability", "RiskTier",
                  "TopDriver", "Contract", "tenure", "MonthlyCharges"]
    table_df = filtered[table_cols].head(100).round(4)
    return fig_dist, fig_scatter, table_df.to_dict("records")


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS — WHAT-IF TAB
# ══════════════════════════════════════════════════════════════════════════════
@app.callback(
    Output("whatif-segment-size",    "children"),
    Output("whatif-customers-saved", "children"),
    Output("whatif-revenue-saved",   "children"),
    Output("whatif-chart",           "figure"),
    Input("discount-slider",  "value"),
    Input("target-segment",   "value"),
    Input("reduction-slider", "value"),
)
def update_whatif(discount_pct, segment, reduction_pct):
    df = raw_df.copy()

    if segment == "Month-to-month":
        seg_df = df[df["Contract"] == "Month-to-month"]
    elif segment == "new":
        seg_df = df[df["tenure"] <= 6]
    elif segment == "high_charge":
        seg_df = df[df["MonthlyCharges"] > 70]
    else:
        seg_df = df[df["PaymentMethod"] == segment]

    seg_size          = len(seg_df)
    churners_in_seg   = (seg_df["Churn"] == "Yes").sum()
    customers_saved   = int(churners_in_seg * reduction_pct / 100)
    rev_at_risk       = seg_df.loc[seg_df["Churn"] == "Yes", "MonthlyCharges"].sum()
    revenue_saved     = rev_at_risk * (reduction_pct / 100) * (1 - discount_pct / 100)
    cost_of_discount  = seg_df["MonthlyCharges"].sum() * (discount_pct / 100)
    net_impact        = revenue_saved - cost_of_discount

    # Cards
    def mini_card(title, val, col):
        return dbc.Card(dbc.CardBody([
            html.H4(val, style={"color": col, "fontWeight": "700", "margin": 0}),
            html.Small(title, style={"color": "#666"}),
        ]), className="text-center shadow-sm", style={"borderTop": f"4px solid {col}"})

    card_seg  = mini_card("Segment Size",      f"{seg_size:,}",          BRAND)
    card_save = mini_card("Customers Saved",   f"{customers_saved:,}",   "#27AE60")
    card_rev  = mini_card("Revenue Saved (net)",f"${net_impact:,.0f}/mo","#27AE60" if net_impact > 0 else "#C0392B")

    # Waterfall chart
    fig = go.Figure(go.Waterfall(
        name="Impact",
        orientation="v",
        measure=["relative", "relative", "relative", "total"],
        x=["Revenue at Risk", f"Retained ({reduction_pct}%)",
           f"Discount Cost ({discount_pct}%)", "Net Monthly Impact"],
        y=[rev_at_risk, revenue_saved - rev_at_risk,
           -cost_of_discount, 0],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        decreasing={"marker": {"color": "#C0392B"}},
        increasing={"marker": {"color": "#27AE60"}},
        totals={"marker": {"color": BRAND}},
        text=[f"${v:,.0f}" for v in [rev_at_risk,
              revenue_saved - rev_at_risk, -cost_of_discount, net_impact]],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"What-If: {discount_pct}% Discount on '{segment}' Segment",
        yaxis_title="Monthly Revenue Impact ($)",
        paper_bgcolor="white",
        margin=dict(t=60, b=40),
        waterfallgap=0.4,
    )

    return card_seg, card_save, card_rev, fig


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n  🚀 Customer Churn Dashboard")
    print("  ▶ Open http://localhost:8050 in your browser\n")
    app.run(debug=True, port=8050)
