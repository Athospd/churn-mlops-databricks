"""Daily batch scoring: every customer in the latest snapshot gets a churn probability from the champion.

Rows are appended to {catalog}.gold.churn_predictions with the model version, so the monitor can follow
predictions over time and, 90 days later, join the real outcome. Re-scoring a snapshot replaces its rows.

Usage (as a job task): score.py <catalog>
"""
import sys

from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
MODEL = f"{cat}.ml.churn_model"
OUT = f"{cat}.gold.churn_predictions"

version = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(MODEL, "champion").version
features = spark.table(f"{cat}.gold.customer_features")
latest = features.agg(F.max("snapshot_date")).first()[0]
keys = features.where(F.col("snapshot_date") == latest).select("customer_id", "snapshot_date")

scored = (FeatureEngineeringClient()
          .score_batch(model_uri=f"models:/{MODEL}/{version}", df=keys, result_type="double")
          .select("customer_id", "snapshot_date", F.col("prediction").alias("churn_probability"),
                  "recency_days", "orders_90d", "spend_365d", "avg_basket_365d", "return_line_share_365d",
                  F.lit(int(version)).alias("model_version"), F.current_timestamp().alias("scored_at")))

if spark.catalog.tableExists(OUT):
    spark.sql(f"DELETE FROM {OUT} WHERE snapshot_date = DATE'{latest}'")
scored.write.mode("append").option("mergeSchema", "true").saveAsTable(OUT)
print(f"scored {keys.count()} customers at snapshot {latest} with v{version}")
