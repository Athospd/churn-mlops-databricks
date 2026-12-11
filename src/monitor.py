"""Drift monitor on the predictions table: create it once, then refresh it after each scoring run.

A time-series data profile by snapshot month: the distribution of each feature and of the predicted
probability, and how far each month drifts from the one before. Databricks writes the results to
<table>_profile_metrics and <table>_drift_metrics in the same schema.

Usage (as a job task): monitor.py <catalog>
"""
import sys

from databricks.sdk import WorkspaceClient

cat = sys.argv[1]
w = WorkspaceClient()
table = w.tables.get(f"{cat}.gold.churn_predictions")
schema = w.schemas.get(f"{cat}.gold")
base = "/api/data-quality/v1/monitors"
path = f"{base}/table/{table.table_id}"

try:
    status = w.api_client.do("GET", path)["data_profiling_config"]["status"]
except Exception:  # no monitor yet; creating it also runs the first refresh
    w.api_client.do("POST", base, body={
        "object_type": "table", "object_id": table.table_id,
        "data_profiling_config": {
            "output_schema_id": schema.schema_id,
            "assets_dir": f"/Workspace/Shared/churn-monitoring/{cat}",  # where its dashboard goes
            "time_series": {"timestamp_column": "snapshot_date", "granularities": ["AGGREGATION_GRANULARITY_1_MONTH"]},
        }})
    print("monitor created")
else:
    assert status != "DATA_PROFILING_STATUS_FAILED", f"monitor failed: {w.api_client.do('GET', path)}"
    if status == "DATA_PROFILING_STATUS_ACTIVE":
        print("refresh started:", w.api_client.do("POST", f"{path}/refreshes", body={}))
    else:
        print("monitor not ready yet, status", status)
