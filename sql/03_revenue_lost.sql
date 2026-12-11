-- Revenue lost and at-risk revenue due to churn
-- Segments by both Contract and Internet Service for deeper insight

SELECT
    Contract,
    InternetService,
    COUNT(*)                                          AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)   AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes'
                 THEN CAST(MonthlyCharges AS REAL)
                 ELSE 0 END), 2
    )                                                 AS monthly_revenue_lost,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes'
                 THEN CAST(
                     CASE WHEN TotalCharges = '' THEN '0'
                          ELSE TotalCharges END AS REAL)
                 ELSE 0 END), 2
    )                                                 AS total_revenue_lost,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                 AS churn_rate_pct
FROM customers
GROUP BY Contract, InternetService
ORDER BY monthly_revenue_lost DESC;
