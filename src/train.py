"""Train a LightGBM churn model on point-in-time features, track it in MLflow, register it in Unity Catalog.

Validation is the last 3 labelled months (a time split). The baseline is recency alone: customers who
ordered longer ago are more likely to have stopped.

Usage (as a job task): train.py <catalog>
"""
import sys

import lightgbm as lgb
import mlflow
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from sklearn.metrics import roc_auc_score

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
FEATURES = ["recency_days", "tenure_days", "orders_90d", "orders_365d", "spend_365d", "avg_basket_365d",
            "return_line_share_365d"]
MODEL = f"{cat}.ml.churn_model"


class ChurnModel(mlflow.pyfunc.PythonModel):
    """Returns the churn probability, not the class, so the threshold stays a business choice."""

    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        return self.model.predict_proba(model_input[FEATURES])[:, 1]


mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Shared/churn-mlops-{cat}")
fe = FeatureEngineeringClient()
training_set = fe.create_training_set(
    df=spark.table(f"{cat}.gold.churn_labels"),
    feature_lookups=[FeatureLookup(table_name=f"{cat}.gold.customer_features", lookup_key="customer_id",
                                   timestamp_lookup_key="snapshot_date", feature_names=FEATURES)],
    label="churn")
df = training_set.load_df().toPandas()

months = sorted(df.snapshot_date.unique())
valid_from = months[-3]
train, valid = df[df.snapshot_date < valid_from], df[df.snapshot_date >= valid_from]
assert len(train) and len(valid), "need data before and after the validation cut"

with mlflow.start_run(run_name="lgbm") as run:
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, verbose=-1)
    model = lgb.LGBMClassifier(**params).fit(train[FEATURES], train.churn)
    auc = roc_auc_score(valid.churn, model.predict_proba(valid[FEATURES])[:, 1])
    baseline = roc_auc_score(valid.churn, valid.recency_days)
    mlflow.log_params({**params, "valid_from": str(pd.Timestamp(valid_from).date())})
    mlflow.log_metrics({"valid_auc": auc, "baseline_auc": baseline, "n_train": len(train), "n_valid": len(valid),
                        "valid_churn_rate": valid.churn.mean()})
    fe.log_model(model=ChurnModel(model), artifact_path="model", flavor=mlflow.pyfunc,
                 training_set=training_set, registered_model_name=MODEL)

client = MlflowClient()
version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL}'")
              if v.run_id == run.info.run_id)
# shortcut: promotes every new version; the champion/challenger gate replaces this in the next step.
client.set_registered_model_alias(MODEL, "champion", version)
print(f"valid AUC {auc:.3f} vs recency baseline {baseline:.3f}; {MODEL} v{version} is champion")
