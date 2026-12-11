-- Churn rate by tenure group
-- Insight: New customers (0-6 months) are highest churn risk

SELECT
    CASE
        WHEN tenure BETWEEN 0  AND 6  THEN '0-6 months (New)'
        WHEN tenure BETWEEN 7  AND 12 THEN '7-12 months (Growing)'
        WHEN tenure BETWEEN 13 AND 24 THEN '13-24 months (Maturing)'
        WHEN tenure BETWEEN 25 AND 48 THEN '25-48 months (Established)'
        ELSE '49+ months (Loyal)'
    END                                               AS tenure_group,
    COUNT(*)                                          AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)   AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                 AS churn_rate_pct,
    ROUND(AVG(CAST(MonthlyCharges AS REAL)), 2)       AS avg_monthly_charge
FROM customers
GROUP BY tenure_group
ORDER BY
    CASE
        WHEN tenure_group LIKE '0-6%'   THEN 1
        WHEN tenure_group LIKE '7-12%'  THEN 2
        WHEN tenure_group LIKE '13-24%' THEN 3
        WHEN tenure_group LIKE '25-48%' THEN 4
        ELSE 5
    END;
