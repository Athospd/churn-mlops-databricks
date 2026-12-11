"""Gold: one feature row per customer per monthly snapshot, and the churn labels.

A snapshot on date D only uses invoices before D. The label for D is 1 when the customer places no
order in [D, D + 90 days). Only customers who ordered in the year before D are scored.

Usage (as a job task): features.py <catalog>
"""
import sys

from databricks.feature_engineering import FeatureEngineeringClient
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
HORIZON = 90

spark.sql(f"""
CREATE OR REPLACE TEMP VIEW snapshots AS
SELECT explode(sequence(
  date_trunc('MONTH', min(invoice_ts)) + INTERVAL 3 MONTHS,
  date_trunc('MONTH', max(invoice_ts)), INTERVAL 1 MONTH)) AS snapshot_date
FROM {cat}.silver.invoice_lines
""")

features = spark.sql(f"""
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
FROM snapshots s
JOIN {cat}.silver.invoice_lines l
  ON l.invoice_ts < s.snapshot_date AND l.invoice_ts >= s.snapshot_date - INTERVAL 365 DAYS
GROUP BY l.customer_id, s.snapshot_date
HAVING max(CASE WHEN NOT is_return THEN invoice_ts END) IS NOT NULL
""")

table = f"{cat}.gold.customer_features"
fe = FeatureEngineeringClient()
if spark.catalog.tableExists(table):
    fe.write_table(name=table, df=features, mode="merge")
else:
    fe.create_table(name=table, primary_keys=["customer_id", "snapshot_date"], timeseries_column="snapshot_date",
                    df=features, description="Customer purchase behaviour at monthly snapshots (Online Retail II).")

# Labels only where the full 90-day window is already in the data.
spark.sql(f"""
CREATE OR REPLACE TABLE {cat}.gold.churn_labels AS
SELECT f.customer_id, f.snapshot_date,
  CASE WHEN count(l.invoice) = 0 THEN 1 ELSE 0 END AS churn
FROM {table} f
LEFT JOIN {cat}.silver.invoice_lines l
  ON l.customer_id = f.customer_id AND NOT l.is_return
 AND l.invoice_ts >= f.snapshot_date AND l.invoice_ts < f.snapshot_date + INTERVAL {HORIZON} DAYS
WHERE f.snapshot_date + INTERVAL {HORIZON} DAYS <= (SELECT max(invoice_ts) FROM {cat}.silver.invoice_lines)
GROUP BY f.customer_id, f.snapshot_date
""")
print(spark.sql(f"SELECT count(*) n, avg(churn) rate, count(DISTINCT snapshot_date) months "
                f"FROM {cat}.gold.churn_labels").collect())
