-- Cohort Retention Analysis
-- Groups customers by tenure cohort and tracks retention rate across months
-- Note: This dataset doesn't have a signup date, so we simulate cohorts
-- using tenure buckets as a proxy for "months since acquisition"

WITH cohort_base AS (
    SELECT
        customerID,
        tenure,
        Churn,
        MonthlyCharges,
        CASE
            WHEN tenure BETWEEN 0  AND 6  THEN 'Cohort_0-6'
            WHEN tenure BETWEEN 7  AND 12 THEN 'Cohort_7-12'
            WHEN tenure BETWEEN 13 AND 24 THEN 'Cohort_13-24'
            WHEN tenure BETWEEN 25 AND 48 THEN 'Cohort_25-48'
            ELSE 'Cohort_49+'
        END AS cohort
    FROM customers
),
cohort_summary AS (
    SELECT
        cohort,
        COUNT(*)                                                AS total_in_cohort,
        SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END)          AS still_active,
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
        ROUND(
            100.0 * SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END) / COUNT(*), 2
        )                                                       AS retention_rate_pct,
        ROUND(AVG(CAST(MonthlyCharges AS REAL)), 2)             AS avg_charge,
        ROUND(SUM(
            CASE WHEN Churn = 'No'
                 THEN CAST(MonthlyCharges AS REAL) ELSE 0 END
        ), 2)                                                   AS retained_mrr
    FROM cohort_base
    GROUP BY cohort
)
SELECT *
FROM cohort_summary
ORDER BY
    CASE cohort
        WHEN 'Cohort_0-6'   THEN 1
        WHEN 'Cohort_7-12'  THEN 2
        WHEN 'Cohort_13-24' THEN 3
        WHEN 'Cohort_25-48' THEN 4
        ELSE 5
    END;
