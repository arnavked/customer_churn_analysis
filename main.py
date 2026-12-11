"""
Customer Churn Analysis -- Main Entry Point
Run the full pipeline end-to-end with one command:
    python main.py
"""

import os, sys, io

# Fix Windows console encoding for special characters
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader      import load_raw, load_to_sqlite
from preprocessing    import clean_and_engineer, get_feature_matrix, save_processed
from eda              import run_eda
from sql_runner       import run_all_queries
from model            import run_model
from report_generator import generate_report


def main():
    print("\n" + "#"*55)
    print("  CUSTOMER CHURN ANALYSIS -- FULL PIPELINE")
    print("#"*55 + "\n")

    # -- Step 1: Load data -----------------------------------------
    print("[STEP 1/6] Loading data...")
    raw_df = load_raw()

    # -- Step 2: SQL analysis --------------------------------------
    print("\n[STEP 2/6] Running SQL analysis...")
    conn        = load_to_sqlite(raw_df)
    sql_results = run_all_queries(conn)
    conn.close()

    # -- Step 3: Feature engineering -------------------------------
    print("\n[STEP 3/6] Preprocessing & feature engineering...")
    clean_df = clean_and_engineer(raw_df)
    save_processed(clean_df)
    X, y = get_feature_matrix(clean_df)

    # -- Step 4: EDA -----------------------------------------------
    print("\n[STEP 4/6] Generating EDA charts...")
    # EDA needs original categoricals + engineered columns: merge them
    eda_cols = ["tenure_group", "charge_ratio", "service_count", "Churn_Binary"]
    eda_df = raw_df.copy()
    eda_df["TotalCharges"] = eda_df["TotalCharges"].replace(" ", 0)
    eda_df["TotalCharges"] = eda_df["TotalCharges"].apply(
        lambda x: float(x) if str(x).strip() != "" else 0.0)
    for col in eda_cols:
        if col in clean_df.columns:
            eda_df[col] = clean_df[col].values
    run_eda(eda_df, sql_results)

    # -- Step 5: Model comparison, calibration, evaluation + SHAP ---
    print("\n[STEP 5/6] Comparing, calibrating, evaluating and explaining models...")
    pipe, metrics, pred_df, shap_values = run_model(X, y, raw_df)

    # -- Step 6: PDF Report ----------------------------------------
    print("\n[STEP 6/6] Generating PDF report...")
    report_path = generate_report(metrics, pred_df, sql_results, raw_df)

    # -- Summary ---------------------------------------------------
    print("\n" + "="*55)
    print("  PIPELINE COMPLETE")
    print("="*55)
    print(f"  Predictions : data/processed/churn_predictions.csv")
    print(f"  Charts      : reports/figures/  (10 files)")
    print(f"  PDF Report  : reports/churn_report.pdf")
    print(f"  Model       : reports/churn_model.pkl")
    print("  Dashboard   : python dashboard/app.py  -->  http://localhost:8050")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
