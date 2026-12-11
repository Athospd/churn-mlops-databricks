# Churn MLOps on Databricks

An end-to-end MLOps project on Databricks: raw event files to a churn model served by a REST API,
with tests, CI/CD and monitoring. Built alongside the video "MLOps 101 on Databricks".

**Status: in progress.** Working today in the dev catalog, as one Lakeflow Job deployed with an Asset Bundle:

```
ingest (Auto Loader) -> check silver -> features (point-in-time) -> check gold
  -> train (LightGBM + Optuna, MLflow) -> validate (champion/challenger gate)
  -> serve (Model Serving + online feature store) -> load test
```

| Result | Value |
|---|---|
| Validation AUC, last 3 labelled months | 0.803 (recency-only baseline: 0.744) |
| Endpoint latency, 300 requests, 4 concurrent | p50 30 ms, p95 60 ms, p99 101 ms |

CI/CD: a pull request runs the unit tests, then deploys and runs the bundle in staging; a merge to `main` does the same in prod (`.github/workflows/ci.yml`, service-principal auth).

Next: daily batch scoring and drift monitoring.

Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0), real invoices from a UK online retailer, 2009-2011. Churn = no order in the next 90 days. `scripts/replay.py` uploads it as daily files to imitate data arriving over time.

## Run it

Needs a Databricks workspace (Free Edition works) and the Databricks CLI logged in.

```sh
# catalogs churn_dev / churn_staging / churn_prod with schemas bronze, silver, gold, ml and volume bronze.landing
python scripts/replay.py --xlsx path/to/online_retail_II.xlsx --until 2011-09-30 --target dev
databricks bundle deploy
databricks bundle run churn_pipeline
pytest tests   # local, needs pyspark and Java
```

## Layout

| Path | What |
|---|---|
| `databricks.yml` | Asset Bundle: jobs, pipeline, experiment, endpoint; targets `dev`, `staging`, `prod` |
| `src/ingest.py` | Auto Loader into bronze, then silver and gold (Unity Catalog, one catalog per environment) |
| `src/features.py`, `src/churn_sql.py` | Feature table with point-in-time lookups |
| `src/train.py` | LightGBM + Optuna, tracked in MLflow, registered in Unity Catalog |
| `src/validate.py`, `src/checks.py` | Champion vs challenger gate: metric, signature, latency |
| `src/serve.py`, `src/load_test.py` | Serving endpoint config and load test |
| `src/monitor/` | Inference table monitoring and retrain trigger |
| `tests/` | Unit tests for feature code, data checks |
| `.github/workflows/` | PR: tests + deploy to staging; main: deploy to prod |
