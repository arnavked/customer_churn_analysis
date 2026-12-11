-- Tenure-band status segmentation for a single snapshot.
-- This is not acquisition-cohort or month-over-month retention analysis.

WITH tenure_segment_base AS (
    SELECT
        customerID,
        tenure,
        Churn,
        MonthlyCharges,
        CASE
            WHEN tenure BETWEEN 0  AND 6  THEN 'Tenure_0-6'
            WHEN tenure BETWEEN 7  AND 12 THEN 'Tenure_7-12'
            WHEN tenure BETWEEN 13 AND 24 THEN 'Tenure_13-24'
            WHEN tenure BETWEEN 25 AND 48 THEN 'Tenure_25-48'
            ELSE 'Tenure_49+'
        END AS tenure_band
    FROM customers
),
tenure_segment_summary AS (
    SELECT
        tenure_band,
        COUNT(*)                                                AS customers,
        SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END)          AS currently_active,
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
        ROUND(
            100.0 * SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END) / COUNT(*), 2
        )                                                       AS snapshot_active_share_pct,
        ROUND(AVG(CAST(MonthlyCharges AS REAL)), 2)             AS avg_monthly_charge,
        ROUND(SUM(
            CASE WHEN Churn = 'No'
                 THEN CAST(MonthlyCharges AS REAL) ELSE 0 END
        ), 2)                                                   AS active_customer_mrr
    FROM tenure_segment_base
    GROUP BY tenure_band
)
SELECT *
FROM tenure_segment_summary
ORDER BY
    CASE tenure_band
        WHEN 'Tenure_0-6'   THEN 1
        WHEN 'Tenure_7-12'  THEN 2
        WHEN 'Tenure_13-24' THEN 3
        WHEN 'Tenure_25-48' THEN 4
        ELSE 5
    END;

