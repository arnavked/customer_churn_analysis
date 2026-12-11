-- Historical and recurring-charge measures for a single churn snapshot.
-- The dataset cannot measure future revenue lost or revenue at risk.

SELECT
    Contract,
    InternetService,
    COUNT(*)                                          AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)   AS churned_customers,
    ROUND(SUM(CASE WHEN Churn = 'No'
                   THEN CAST(MonthlyCharges AS REAL) ELSE 0 END), 2)
                                                      AS active_customer_mrr,
    ROUND(SUM(CASE WHEN Churn = 'Yes'
                   THEN CAST(MonthlyCharges AS REAL) ELSE 0 END), 2)
                                                      AS churned_customer_monthly_charge_run_rate,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes'
                 THEN CASE WHEN TRIM(TotalCharges) = '' THEN 0
                           ELSE CAST(TotalCharges AS REAL) END
                 ELSE 0 END), 2
    )                                                 AS historical_total_charges_churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                 AS churn_rate_pct
FROM customers
GROUP BY Contract, InternetService
ORDER BY churned_customer_monthly_charge_run_rate DESC;
