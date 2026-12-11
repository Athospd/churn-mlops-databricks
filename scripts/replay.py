"""Replay the Online Retail II invoices into a landing volume as one CSV file per day.

The real data is one spreadsheet; production data arrives as files over time. This script fakes the
arrival: it writes daily files locally, then uploads the days up to --until, so Auto Loader sees new
files on each run.

    python scripts/replay.py --xlsx ../data/online_retail_II.xlsx --until 2011-06-30 --target dev

Data: UCI Online Retail II, CC BY 4.0, https://archive.ics.uci.edu/dataset/502/online+retail+ii
"""
import argparse
import pathlib
import subprocess

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--xlsx", required=True)
p.add_argument("--until", required=True, help="last invoice day to upload, YYYY-MM-DD")
p.add_argument("--target", default="dev", choices=["dev", "staging", "prod"])
p.add_argument("--profile", default="mlops")
p.add_argument("--databricks", default="databricks", help="path to the Databricks CLI")
a = p.parse_args()

out = pathlib.Path(a.xlsx).parent / "daily"
if not out.exists():
    text = {c: str for c in ["Invoice", "StockCode", "Description", "Country"]}
    d = pd.concat(pd.read_excel(a.xlsx, sheet_name=None, dtype=text).values(), ignore_index=True)
    out.mkdir()
    for day, g in d.groupby(d.InvoiceDate.dt.date):
        g.to_csv(out / f"invoices_{day}.csv", index=False)

batch = out.parent / f"upload_{a.until}"
batch.mkdir(exist_ok=True)
for f in sorted(out.glob("invoices_*.csv")):
    if f.stem.removeprefix("invoices_") <= a.until:
        (batch / f.name).write_bytes(f.read_bytes())
dest = f"dbfs:/Volumes/churn_{a.target}/bronze/landing/invoices"
subprocess.run([a.databricks, "fs", "cp", "-r", "--overwrite", str(batch), dest, "-p", a.profile], check=True)
print(f"uploaded {len(list(batch.iterdir()))} daily files to {dest}")
