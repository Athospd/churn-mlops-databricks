# Probe: can Free Edition train LightGBM, log to MLflow and register in Unity Catalog?
import mlflow, lightgbm as lgb
from sklearn.datasets import make_classification
from mlflow.models import infer_signature

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/mlops_probe")
X, y = make_classification(n_samples=2000, n_features=5, random_state=0)  # simulated, probe only
with mlflow.start_run():
    m = lgb.LGBMClassifier(n_estimators=50, verbose=-1).fit(X, y)
    mlflow.sklearn.log_model(m, name="model", signature=infer_signature(X, m.predict_proba(X)[:, 1]),
                             registered_model_name="mlops_probe.default.probe_model", input_example=X[:2])
print("REGISTERED OK")
