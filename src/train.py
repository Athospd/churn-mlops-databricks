"""Tune a LightGBM churn model with Optuna, track every trial in MLflow, register the best as `challenger`.

Validation is the last 3 labelled months (a time split). The baseline is recency alone: customers who
ordered longer ago are more likely to have stopped. Promotion to `champion` is validate.py's job.

Usage (as a job task): train.py <catalog> [n_trials]
"""
import sys

import lightgbm as lgb
import mlflow
import optuna
import pandas as pd
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from sklearn.metrics import roc_auc_score

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
N_TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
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


def fit(params):
    return lgb.LGBMClassifier(**params, verbose=-1).fit(train[FEATURES], train.churn)


def auc(model):
    return roc_auc_score(valid.churn, model.predict_proba(valid[FEATURES])[:, 1])


def objective(trial):
    params = dict(n_estimators=trial.suggest_int("n_estimators", 50, 600),
                  learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                  num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
                  min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
                  subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                  colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0))
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        score = auc(fit(params))
        mlflow.log_params(params)
        mlflow.log_metric("valid_auc", score)
    return score


with mlflow.start_run(run_name="lgbm-optuna") as run:
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS)
    best = {**study.best_params, "subsample_freq": 1}
    model = fit(best)
    baseline = roc_auc_score(valid.churn, valid.recency_days)
    mlflow.log_params({**best, "valid_from": str(pd.Timestamp(valid_from).date()), "n_trials": N_TRIALS})
    mlflow.log_metrics({"valid_auc": auc(model), "baseline_auc": baseline, "n_train": len(train),
                        "n_valid": len(valid), "valid_churn_rate": valid.churn.mean()})
    fe.log_model(model=ChurnModel(model), artifact_path="model", flavor=mlflow.pyfunc,
                 training_set=training_set, registered_model_name=MODEL)

client = MlflowClient()
version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL}'")
              if v.run_id == run.info.run_id)
client.set_registered_model_alias(MODEL, "challenger", version)
print(f"valid AUC {auc(model):.3f} vs recency baseline {baseline:.3f}; {MODEL} v{version} is challenger")
