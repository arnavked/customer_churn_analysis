-- Churn rate and revenue lost by contract type
-- Insight: Month-to-month customers should have dramatically higher churn

SELECT
    Contract,
    COUNT(*)                                          AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)   AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                 AS churn_rate_pct,
    ROUND(SUM(
        CASE WHEN Churn = 'Yes' THEN CAST(MonthlyCharges AS REAL) ELSE 0 END
    ), 2)                                             AS monthly_revenue_lost,
    ROUND(AVG(CAST(MonthlyCharges AS REAL)), 2)       AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;
