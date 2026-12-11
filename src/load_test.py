"""Latency check: send real customer IDs to the endpoint at a steady rate and record the slow tail.

Warm-up requests come first, so a cold start (scale to zero) does not count as model latency; the
first request is recorded separately (it is a cold start only if the endpoint had scaled to zero). Results go to {catalog}.ml.latency_checks, one row per run.
Fails the task when p99 is above MAX_P99_MS.

Usage (as a job task): load_test.py <catalog> <endpoint_name> [n_requests]
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from databricks.sdk import WorkspaceClient
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
cat, endpoint = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
CONCURRENCY = 4
MAX_P99_MS = 500

w = WorkspaceClient()
TODAY = time.strftime("%Y-%m-%d")  # point-in-time lookup: the latest snapshot on or before today
ids = [r[0] for r in spark.sql(f"SELECT DISTINCT customer_id FROM {cat}.gold.customer_features "
                               f"ORDER BY rand(42) LIMIT {N}").collect()]


def call(cid):
    t = time.perf_counter()
    out = w.serving_endpoints.query(name=endpoint, dataframe_records=[{"customer_id": cid, "snapshot_date": TODAY}])
    assert 0 <= out.predictions[0] <= 1, out.predictions
    return (time.perf_counter() - t) * 1000


first_ms = call(ids[0])
for cid in ids[1:6]:
    call(cid)
with ThreadPoolExecutor(CONCURRENCY) as pool:
    ms = np.array(list(pool.map(call, ids)))

p50, p95, p99 = np.percentile(ms, [50, 95, 99])
version = w.serving_endpoints.get(endpoint).config.served_entities[0].entity_version
spark.createDataFrame([(endpoint, int(version), len(ms), CONCURRENCY, float(first_ms), float(p50), float(p95),
                        float(p99))],
                      "endpoint string, model_version int, n int, concurrency int, first_request_ms double, "
                      "p50_ms double, p95_ms double, p99_ms double") \
    .selectExpr("*", "current_timestamp() AS checked_at") \
    .write.mode("append").saveAsTable(f"{cat}.ml.latency_checks")
print(f"first request {first_ms:.0f} ms; p50 {p50:.0f} / p95 {p95:.0f} / p99 {p99:.0f} ms over {len(ms)} requests")
assert p99 <= MAX_P99_MS, f"p99 {p99:.0f} ms is above the {MAX_P99_MS} ms target"
