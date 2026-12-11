"""
Customer Churn Analysis — EDA Module
Generates and saves all exploratory charts to reports/figures/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR  = os.path.join(BASE_DIR, "reports", "figures")

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE   = {"No": "#4C72B0", "Yes": "#DD8452"}
STAY_COL  = "#4C72B0"
CHURN_COL = "#DD8452"

plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FAFAFA",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})


def _save(fig, name: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[eda] Saved {name}")
    return path


# ── 1. Churn Distribution Donut ──────────────────────────────────────────────
def plot_churn_donut(df: pd.DataFrame) -> str:
    counts = df["Churn"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=[STAY_COL, CHURN_COL],
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
        textprops={"fontsize": 14},
    )
    for autotext in autotexts:
        autotext.set_fontsize(13)
        autotext.set_fontweight("bold")
    ax.set_title("Customer Churn Distribution", fontsize=16, fontweight="bold", pad=20)
    centre = plt.Circle((0, 0), 0.4, color="#FAFAFA")
    ax.add_patch(centre)
    ax.text(0, 0, f"{counts['Yes']:,}\nChurned", ha="center", va="center",
            fontsize=13, fontweight="bold", color=CHURN_COL)
    return _save(fig, "01_churn_donut.png")


# ── 2. Churn Rate by Contract Type ───────────────────────────────────────────
def plot_churn_by_contract(df: pd.DataFrame) -> str:
    order = ["Month-to-month", "One year", "Two year"]
    grp = (
        df.groupby("Contract")["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reindex(order)
        .reset_index()
    )
    grp.columns = ["Contract", "Churn_Rate"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(grp["Contract"], grp["Churn_Rate"],
                   color=[CHURN_COL, "#E8B88A", "#A8C8F0"], edgecolor="none", height=0.5)
    for bar, val in zip(bars, grp["Churn_Rate"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=12, fontweight="bold")
    ax.set_xlabel("Churn Rate (%)", fontsize=12)
    ax.set_title("Churn Rate by Contract Type", fontsize=15, fontweight="bold")
    ax.set_xlim(0, grp["Churn_Rate"].max() + 12)
    ax.invert_yaxis()
    return _save(fig, "02_churn_by_contract.png")


# ── 3. Monthly Charges Distribution (Violin) ─────────────────────────────────
def plot_monthly_charges_violin(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df, x="Churn", y="MonthlyCharges",
                   palette=PALETTE, ax=ax, inner="quartile",
                   cut=0, linewidth=1.5)
    ax.set_title("Monthly Charges by Churn Status", fontsize=15, fontweight="bold")
    ax.set_xlabel("Churn", fontsize=12)
    ax.set_ylabel("Monthly Charges ($)", fontsize=12)
    churned_mean = df[df.Churn == "Yes"]["MonthlyCharges"].mean()
    stayed_mean  = df[df.Churn == "No"]["MonthlyCharges"].mean()
    ax.axhline(churned_mean, color=CHURN_COL, linestyle="--", alpha=0.7,
               label=f"Churned mean: ${churned_mean:.0f}")
    ax.axhline(stayed_mean,  color=STAY_COL,  linestyle="--", alpha=0.7,
               label=f"Stayed mean:  ${stayed_mean:.0f}")
    ax.legend(fontsize=10)
    return _save(fig, "03_monthly_charges_violin.png")


# ── 4. Churn by Tenure Group (Stacked Bar) ───────────────────────────────────
def plot_churn_by_tenure(df: pd.DataFrame) -> str:
    order = ["0-6 mo (New)", "7-12 mo (Growing)",
             "13-24 mo (Maturing)", "25-48 mo (Established)", "49+ mo (Loyal)"]
    grp = df.groupby(["tenure_group", "Churn"]).size().unstack(fill_value=0)
    grp = grp.reindex([o for o in order if o in grp.index])
    grp_pct = grp.div(grp.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    grp_pct.plot(kind="bar", stacked=True, ax=ax,
                 color=[STAY_COL, CHURN_COL], edgecolor="none", width=0.6)
    for i, (idx, row) in enumerate(grp_pct.iterrows()):
        churn_val = row.get("Yes", 0)
        ax.text(i, row.get("No", 0) + churn_val / 2,
                f"{churn_val:.0f}%", ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")
    ax.set_title("Churn Rate by Tenure Group", fontsize=15, fontweight="bold")
    ax.set_xlabel("Tenure Group", fontsize=12)
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(["Stayed", "Churned"], loc="upper right")
    return _save(fig, "04_churn_by_tenure.png")


# ── 5. Correlation Heatmap (top numeric features) ────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges",
                "SeniorCitizen", "charge_ratio", "service_count", "Churn_Binary"]
    sub = df[[c for c in num_cols if c in df.columns]].copy()
    corr = sub.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 10})
    ax.set_title("Feature Correlation Matrix", fontsize=15, fontweight="bold", pad=15)
    plt.xticks(rotation=35, ha="right")
    return _save(fig, "05_correlation_heatmap.png")


# ── 6. Current Active Share by Tenure Band ───────────────────────────────────
def plot_tenure_active_share(sql_results: dict) -> str:
    key = "04_tenure_band_status"
    if key not in sql_results:
        print("[eda] Tenure-band data not found, skipping.")
        return ""
    cdf = sql_results[key].copy()
    cdf = cdf.set_index("tenure_band")[["snapshot_active_share_pct"]].T

    fig, ax = plt.subplots(figsize=(10, 2.5))
    sns.heatmap(cdf, annot=True, fmt=".1f", cmap="YlGn",
                ax=ax, linewidths=0.5, cbar_kws={"label": "Currently active (%)"},
                annot_kws={"size": 12, "weight": "bold"})
    ax.set_title("Currently Active Share by Tenure Band (Snapshot)",
                 fontsize=14, fontweight="bold")
    ax.set_yticklabels(["Active share %"], rotation=0)
    return _save(fig, "06_tenure_active_share.png")


# ── 7. Churn by Payment Method ───────────────────────────────────────────────
def plot_churn_by_payment(df: pd.DataFrame) -> str:
    grp = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .sort_values(ascending=True)
        .reset_index()
    )
    grp.columns = ["PaymentMethod", "Churn_Rate"]
    colors = [CHURN_COL if r > 30 else STAY_COL for r in grp["Churn_Rate"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(grp["PaymentMethod"], grp["Churn_Rate"],
                   color=colors, edgecolor="none", height=0.5)
    for bar, val in zip(bars, grp["Churn_Rate"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")
    ax.set_xlabel("Churn Rate (%)", fontsize=12)
    ax.set_title("Churn Rate by Payment Method", fontsize=15, fontweight="bold")
    ax.set_xlim(0, grp["Churn_Rate"].max() + 12)
    legend_patches = [
        mpatches.Patch(color=CHURN_COL, label="High churn (>30%)"),
        mpatches.Patch(color=STAY_COL,  label="Low churn"),
    ]
    ax.legend(handles=legend_patches, fontsize=10)
    return _save(fig, "07_churn_by_payment.png")


def run_eda(df: pd.DataFrame, sql_results: dict = None) -> list:
    """Run all EDA plots and return list of saved file paths."""
    sql_results = sql_results or {}
    paths = []
    paths.append(plot_churn_donut(df))
    paths.append(plot_churn_by_contract(df))
    paths.append(plot_monthly_charges_violin(df))
    if "tenure_group" in df.columns:
        paths.append(plot_churn_by_tenure(df))
    paths.append(plot_correlation_heatmap(df))
    paths.append(plot_tenure_active_share(sql_results))
    paths.append(plot_churn_by_payment(df))
    print(f"[eda] Generated {len(paths)} figures → {FIG_DIR}")
    return paths
