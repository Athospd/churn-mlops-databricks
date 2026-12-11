# Churn MLOps on Databricks

An end-to-end MLOps project on Databricks: raw event files to a churn model served by a REST API,
with tests, CI/CD and monitoring. Built alongside the video "MLOps 101 on Databricks".

**Status: in progress.** Platform checks done on Databricks Free Edition (see `scratch/`); the pipeline comes next.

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
