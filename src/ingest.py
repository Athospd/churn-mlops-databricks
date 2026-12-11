"""Bronze and silver: pick up new invoice files with Auto Loader, then clean them.

Usage (as a job task): ingest.py <catalog>
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
cat = sys.argv[1]
landing = f"/Volumes/{cat}/bronze/landing"

# Bronze: raw rows exactly as they came, plus where and when they were read. Auto Loader keeps track
# of the files it has seen in the checkpoint, so each run reads only new files.
cols = {"Invoice": "invoice", "StockCode": "stock_code", "Description": "description", "Quantity": "quantity",
        "InvoiceDate": "invoice_date", "Price": "price", "Customer ID": "customer_id", "Country": "country"}
(spark.readStream.format("cloudFiles")
 .option("cloudFiles.format", "csv").option("header", "true")
 .option("cloudFiles.schemaLocation", f"{landing}/_checkpoints/bronze")
 .load(f"{landing}/invoices")
 .select(*[F.col(f"`{k}`").alias(v) for k, v in cols.items()],
         F.col("_metadata.file_path").alias("_file"), F.current_timestamp().alias("_ingested_at"))
 .writeStream.option("checkpointLocation", f"{landing}/_checkpoints/bronze")
 .trigger(availableNow=True).toTable(f"{cat}.bronze.invoices")
 .awaitTermination())

# Silver: typed, only rows with a customer, exact duplicate lines removed, returns flagged.
silver = (spark.table(f"{cat}.bronze.invoices")
          .where(F.col("customer_id").isNotNull())
          .select("invoice", "stock_code",
                  F.col("quantity").cast("int").alias("quantity"),
                  F.to_timestamp("invoice_date").alias("invoice_ts"),
                  F.col("price").cast("double").alias("price"),
                  F.col("customer_id").cast("double").cast("int").alias("customer_id"),
                  "country")
          .dropDuplicates()
          .withColumn("is_return", F.col("invoice").startswith("C"))
          .withColumn("amount", F.col("quantity") * F.col("price")))
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{cat}.silver.invoice_lines")
print("silver rows:", spark.table(f"{cat}.silver.invoice_lines").count())
