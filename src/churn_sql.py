"""The feature and label definitions, as SQL over the silver invoice lines.

Kept apart from the job scripts so tests can run them on a local Spark session with a few rows.
"""

HORIZON_DAYS = 90


def snapshots_sql(lines):
    """First day of each month, from 3 months after the first invoice to the last invoice's month."""
    return f"""
    SELECT explode(sequence(
      date_trunc('MONTH', min(invoice_ts)) + INTERVAL 3 MONTHS,
      date_trunc('MONTH', max(invoice_ts)), INTERVAL 1 MONTH)) AS snapshot_date
    FROM {lines}"""


def features_sql(lines, snapshots):
    """One row per customer and snapshot, from invoices in the 365 days strictly before the snapshot."""
    return f"""
    SELECT l.customer_id, CAST(s.snapshot_date AS DATE) AS snapshot_date,
      datediff(s.snapshot_date, max(CASE WHEN NOT is_return THEN invoice_ts END))  AS recency_days,
      datediff(s.snapshot_date, min(invoice_ts))                                    AS tenure_days,
      count(DISTINCT CASE WHEN NOT is_return AND invoice_ts >= s.snapshot_date - INTERVAL 90 DAYS
                          THEN invoice END)                                         AS orders_90d,
      count(DISTINCT CASE WHEN NOT is_return THEN invoice END)                      AS orders_365d,
      coalesce(sum(CASE WHEN NOT is_return THEN amount END), 0)                     AS spend_365d,
      coalesce(sum(CASE WHEN NOT is_return THEN amount END), 0)
        / greatest(count(DISTINCT CASE WHEN NOT is_return THEN invoice END), 1)     AS avg_basket_365d,
      avg(CAST(is_return AS INT))                                                   AS return_line_share_365d
    FROM {snapshots} s
    JOIN {lines} l
      ON l.invoice_ts < s.snapshot_date AND l.invoice_ts >= s.snapshot_date - INTERVAL 365 DAYS
    GROUP BY l.customer_id, s.snapshot_date
    HAVING max(CASE WHEN NOT is_return THEN invoice_ts END) IS NOT NULL"""


def labels_sql(features, lines):
    """churn = 1 when no order in [snapshot, snapshot + 90 days); only where that window is in the data."""
    return f"""
    SELECT f.customer_id, f.snapshot_date,
      CASE WHEN count(l.invoice) = 0 THEN 1 ELSE 0 END AS churn
    FROM {features} f
    LEFT JOIN {lines} l
      ON l.customer_id = f.customer_id AND NOT l.is_return
     AND l.invoice_ts >= f.snapshot_date AND l.invoice_ts < f.snapshot_date + INTERVAL {HORIZON_DAYS} DAYS
    WHERE f.snapshot_date + INTERVAL {HORIZON_DAYS} DAYS <= (SELECT max(invoice_ts) FROM {lines})
    GROUP BY f.customer_id, f.snapshot_date"""
