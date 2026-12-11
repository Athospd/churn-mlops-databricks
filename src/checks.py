"""Data checks between silver and gold. A failed check stops the job before features or training.

- silver has rows, and never fewer than at the last run (a collapse means a lost or empty load)
- keys and timestamps are never null, and no invoice is dated in the future
- the gold feature table has one row per customer and snapshot

Counts are kept in {catalog}.silver.load_counts.

Usage (as a job task): checks.py <catalog> <silver|gold>
"""
import sys

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
cat, layer = sys.argv[1], sys.argv[2]
failed = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failed.append(name)


if layer == "silver":
    t = f"{cat}.silver.invoice_lines"
    n = spark.table(t).count()
    log = f"{cat}.silver.load_counts"
    prev = spark.sql(f"SELECT max_by(n, at) FROM {log}").first()[0] if spark.catalog.tableExists(log) else 0
    check(f"silver has rows ({n})", n > 0)
    check(f"silver did not shrink ({prev} -> {n})", n >= (prev or 0))
    nulls = spark.sql(f"SELECT count_if(customer_id IS NULL OR invoice IS NULL OR invoice_ts IS NULL) FROM {t}").first()[0]
    check(f"no null keys or timestamps ({nulls})", nulls == 0)
    future = spark.sql(f"SELECT count_if(invoice_ts > current_timestamp()) FROM {t}").first()[0]
    check(f"no invoices dated in the future ({future})", future == 0)
    if not failed:
        spark.sql(f"SELECT {n} AS n, current_timestamp() AS at").write.mode("append").saveAsTable(log)
else:
    dup = spark.sql(f"SELECT count(*) - count(DISTINCT customer_id, snapshot_date) "
                    f"FROM {cat}.gold.customer_features").first()[0]
    check(f"one feature row per customer and snapshot ({dup} duplicates)", dup == 0)

assert not failed, f"data checks failed: {failed}"
