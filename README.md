# Churn MLOps on Databricks

An end-to-end MLOps project on Databricks: raw event files to a churn model served by a REST API,
with tests, CI/CD and monitoring. Built alongside the video "MLOps 101 on Databricks".

**Status: in progress.** Working today, in the dev catalog: Auto Loader ingest -> silver -> monthly feature table (point-in-time) -> LightGBM tracked in MLflow -> registered in Unity Catalog as `champion`. Validation AUC 0.797 vs 0.744 for a recency-only baseline (last 3 labelled months).

Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0), real invoices from a UK online retailer, 2009-2011. Churn = no order in the next 90 days. `scripts/replay.py` uploads it as daily files to imitate data arriving over time.



## Planned layout

| Path | What |
|---|---|
| `databricks.yml` | Asset Bundle: jobs, pipeline, experiment, endpoint; targets `dev`, `staging`, `prod` |
| `src/ingest/` | Auto Loader into bronze, then silver and gold (Unity Catalog, one catalog per environment) |
| `src/features/` | Feature table with point-in-time lookups |
| `src/train/` | LightGBM + Optuna, tracked in MLflow, registered in Unity Catalog |
| `src/validate/` | Champion vs challenger gate: metric, signature, latency |
| `src/serve/` | Serving endpoint config and load test |
| `src/monitor/` | Inference table monitoring and retrain trigger |
| `tests/` | Unit tests for feature code, data checks |
| `.github/workflows/` | PR: tests + deploy to staging; main: deploy to prod |
