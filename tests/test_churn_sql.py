"""The feature and label SQL on a handful of hand-made invoice lines, on a local Spark session."""
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from churn_sql import features_sql, labels_sql  # noqa: E402

COLS = "invoice string, invoice_ts timestamp, customer_id int, is_return boolean, amount double"


@pytest.fixture(scope="module")
def spark():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # Windows: workers need the same Python
    s = SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false").getOrCreate()
    yield s
    s.stop()


def run(spark, rows, snapshot="2011-06-01"):
    spark.createDataFrame(rows, COLS).createOrReplaceTempView("lines")
    spark.sql(f"SELECT DATE'{snapshot}' AS snapshot_date").createOrReplaceTempView("snaps")
    spark.sql(features_sql("lines", "snaps")).createOrReplaceTempView("feats")
    return ({r.customer_id: r for r in spark.sql("SELECT * FROM feats").collect()},
            {r.customer_id: r.churn for r in spark.sql(labels_sql("feats", "lines")).collect()})


def line(inv, ts, cust, ret=False, amount=10.0):
    return (inv, datetime.fromisoformat(ts), cust, ret, amount)


END = line("Z", "2011-12-01", 99)  # keeps the 90-day label window inside the data


def test_features_ignore_the_future(spark):
    feats, _ = run(spark, [line("A", "2011-05-01", 1), line("B", "2011-06-15", 1, amount=999.0), END])
    assert feats[1].recency_days == 31
    assert feats[1].orders_365d == 1 and feats[1].spend_365d == 10.0  # June order is after the snapshot


def test_returns_are_not_orders(spark):
    feats, _ = run(spark, [line("A", "2011-05-01", 1), line("C1", "2011-05-20", 1, ret=True, amount=-5.0), END])
    assert feats[1].orders_365d == 1 and feats[1].recency_days == 31
    assert feats[1].return_line_share_365d == 0.5


def test_churn_label(spark):
    rows = [line("A", "2011-05-01", 1), line("B", "2011-07-01", 1),   # buys again within 90 days
            line("C", "2011-05-01", 2), line("D", "2011-10-01", 2),   # next order after 90 days
            line("E", "2011-05-01", 3), line("R", "2011-07-01", 3, ret=True),  # only a return
            END]
    _, labels = run(spark, rows)
    assert labels == {1: 0, 2: 1, 3: 1}


def test_customers_without_orders_in_the_year_are_not_scored(spark):
    feats, _ = run(spark, [line("A", "2010-01-01", 1), line("B", "2011-05-01", 2), END])
    assert 1 not in feats and 2 in feats
