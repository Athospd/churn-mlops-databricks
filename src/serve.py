"""Serve the champion behind a REST endpoint that looks up its own features.

1. Publish the feature table to an online store, so the endpoint can read the latest features by key.
2. Create the endpoint, or point it at the current champion version. It scales to zero when idle.

The caller sends {"customer_id": ..., "snapshot_date": <as-of date>}; the endpoint fetches the features and returns the churn
probability.

Usage (as a job task): serve.py <catalog> <endpoint_name>
"""
import sys

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
from mlflow import MlflowClient
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
cat, endpoint = sys.argv[1], sys.argv[2]
MODEL = f"{cat}.ml.churn_model"
FEATURES = f"{cat}.gold.customer_features"
STORE = "churn-online-store"  # one store for all environments: Free Edition allows few

fe = FeatureEngineeringClient()
store = fe.get_online_store(name=STORE) or fe.create_online_store(name=STORE, capacity="CU_1")
spark.sql(f"ALTER TABLE {FEATURES} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
fe.publish_table(online_store=store, source_table_name=FEATURES,
                 online_table_name=f"{FEATURES}_online", publish_mode="TRIGGERED")

version = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(MODEL, "champion").version
entity = ServedEntityInput(name="champion", entity_name=MODEL, entity_version=version,
                           workload_size="Small", scale_to_zero_enabled=True)
w = WorkspaceClient()
if endpoint in [e.name for e in w.serving_endpoints.list()]:
    w.serving_endpoints.update_config_and_wait(name=endpoint, served_entities=[entity])
else:
    w.serving_endpoints.create_and_wait(name=endpoint, config=EndpointCoreConfigInput(name=endpoint, served_entities=[entity]))
print(f"{endpoint} serves {MODEL} v{version}")
