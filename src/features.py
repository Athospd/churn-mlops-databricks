"""Gold: one feature row per customer per monthly snapshot, and the churn labels.

A snapshot on date D only uses invoices before D. The label for D is 1 when the customer places no
order in [D, D + 90 days). Definitions live in churn_sql.py.

Usage (as a job task): features.py <catalog>
"""
import sys

from churn_sql import features_sql, labels_sql, snapshots_sql
from databricks.feature_engineering import FeatureEngineeringClient
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
lines, table = f"{cat}.silver.invoice_lines", f"{cat}.gold.customer_features"

spark.sql(snapshots_sql(lines)).createOrReplaceTempView("snapshots")
features = spark.sql(features_sql(lines, "snapshots"))

fe = FeatureEngineeringClient()
if spark.catalog.tableExists(table):
    fe.write_table(name=table, df=features, mode="merge")
else:
    fe.create_table(name=table, primary_keys=["customer_id", "snapshot_date"], timeseries_column="snapshot_date",
                    df=features, description="Customer purchase behaviour at monthly snapshots (Online Retail II).")

spark.sql(f"CREATE OR REPLACE TABLE {cat}.gold.churn_labels AS {labels_sql(table, lines)}")
print(spark.sql(f"SELECT count(*) n, avg(churn) rate, count(DISTINCT snapshot_date) months "
                f"FROM {cat}.gold.churn_labels").collect())
