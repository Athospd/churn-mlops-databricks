"""The promotion gate: the challenger becomes champion only if it is at least as good on recent data.

Both models score the same rows, the last 3 labelled months, through the feature store, the same way
batch scoring does. Checks: the challenger returns a probability for every row, and its AUC is not
lower than the champion's by more than MAX_AUC_DROP. With no champion yet, a challenger that beats the
recency baseline is promoted. The rule itself lives in gate.py, where it is unit-tested.

Usage (as a job task): validate.py <catalog>
"""
import sys

from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score

from gate import decide

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
MODEL = f"{cat}.ml.churn_model"

client = MlflowClient(registry_uri="databricks-uc")
fe = FeatureEngineeringClient()
labels = spark.table(f"{cat}.gold.churn_labels")
last = [r[0] for r in labels.select("snapshot_date").distinct().orderBy(F.desc("snapshot_date")).limit(3).collect()]
recent = labels.where(F.col("snapshot_date").isin(last))


def score(alias):
    s = fe.score_batch(model_uri=f"models:/{MODEL}@{alias}", df=recent, result_type="double").toPandas()
    assert s.prediction.notna().all() and s.prediction.between(0, 1).all(), f"{alias}: bad probabilities"
    return roc_auc_score(s.churn, s.prediction), roc_auc_score(s.churn, s.recency_days)


aliases = client.get_registered_model(MODEL).aliases
challenger = int(aliases["challenger"])
chall_auc, baseline = score("challenger")
if "champion" in aliases:
    champ_auc, _ = score("champion")
    promote = decide(chall_auc, champ_auc, baseline)
    msg = f"challenger v{challenger} AUC {chall_auc:.3f} vs champion v{aliases['champion']} {champ_auc:.3f}"
else:
    promote = decide(chall_auc, None, baseline)
    msg = f"no champion yet; challenger v{challenger} AUC {chall_auc:.3f} vs recency baseline {baseline:.3f}"

if promote:
    client.set_registered_model_alias(MODEL, "champion", challenger)
print(("PROMOTED: " if promote else "KEPT CHAMPION: ") + msg)
