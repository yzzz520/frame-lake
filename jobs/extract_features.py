"""PySpark job: extract per-frame features from a dataset version into Parquet.

Input
-----
A frame index JSONL written by ``python -m framelake.cli spark`` (or by
``frame-index`` export). One object per line::

    {"frame_id": 12, "asset_id": 5, "split": "train", "group_id": "g00003",
     "label": "pano", "quality_bucket": "A", "phash": "8fe2...", "path": "D:/...png",
     "width": 384, "height": 288}

Output
------
Parquet under ``--output``, **partitioned by ``split``**. Each row carries the
catalog fields plus the derived features defined in
:mod:`framelake.feature_store` (brightness, Laplacian variance, scores, aspect
ratio, dimension bucket, 16 nibble counts of the pHash).

Run it
------
::

    python jobs/extract_features.py --frames var/spark/frames.jsonl \\
        --output data/parquet/features --master local[2]

The distributed part is real: the frame index is read through Spark, rows are
processed inside ``RDD.map`` on the executors (Pillow decode happens worker-side,
not in the driver), and the result is written as a partitioned Parquet dataset.

Note on the ABI: the job uses the RDD API rather than ``mapInPandas`` on purpose —
``mapInPandas`` requires pyarrow, and this project deliberately keeps its
dependency set small. Parquet writing is native to Spark and needs neither pyarrow
nor pandas.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from framelake.feature_store import FEATURE_COLUMNS, process_index_row

# The per-row work lives in an installed module (framelake.feature_store) on
# purpose: Spark serialises the map function by reference, so a function defined
# here — in a script loaded by path — would raise ModuleNotFoundError on the
# workers. ``process_index_row`` is importable from any worker that has the
# package installed, which is exactly the deployment contract.


def build_schemas():
    """Input and output StructTypes, both derived from ``FEATURE_COLUMNS``."""
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
    )

    input_schema = StructType(
        [
            StructField("frame_id", IntegerType(), False),
            StructField("asset_id", IntegerType(), True),
            StructField("split", StringType(), False),
            StructField("group_id", StringType(), True),
            StructField("label", StringType(), True),
            StructField("quality_bucket", StringType(), True),
            StructField("phash", StringType(), True),
            StructField("path", StringType(), True),
            StructField("width", IntegerType(), True),
            StructField("height", IntegerType(), True),
        ]
    )

    type_map = {"int": IntegerType(), "double": DoubleType(), "str": StringType()}
    output_schema = StructType(
        [
            StructField(name, type_map[kind], name != "frame_id" and name != "split")
            for name, kind in FEATURE_COLUMNS
        ]
    )
    return input_schema, output_schema


def _process_row(row):
    """Kept for callers that import it directly; delegates to the package."""
    return process_index_row(row)


def run(spark, frames_path: str | Path, output: str | Path, partitions: int = 4):
    """Read the frame index, extract features, write partitioned Parquet."""
    # Validation runs before the pyspark import on purpose: a bad argument should
    # raise the same error with or without the [spark] extra installed.
    if partitions <= 0:
        raise ValueError("partitions must be positive")
    frames_file = Path(frames_path)
    if not frames_file.exists():
        raise FileNotFoundError(f"frame index not found: {frames_file}")
    input_schema, output_schema = build_schemas()

    started = time.perf_counter()
    frames = spark.read.schema(input_schema).json(str(frames_file))
    input_count = frames.count()
    if input_count == 0:
        raise ValueError(f"frame index is empty: {frames_path}")

    # More slices than executors is fine (task-level parallelism); this keeps one
    # JVM from serialising a 500-row batch into a single task.
    from pyspark.sql import functions as F

    frame_rows = frames.repartition(max(1, int(partitions)))
    extracted = frame_rows.rdd.map(process_index_row)
    features = spark.createDataFrame(extracted, schema=output_schema)

    (
        features.write.mode("overwrite")
        .partitionBy("split")
        .parquet(str(output))
    )

    # Count from the *written* dataset, not from the RDD: re-counting the RDD would
    # re-decode every image (the map is not cached), which triples the job time for
    # a number we can read back from Parquet for free.
    written = spark.read.parquet(str(output))
    per_split = {
        row["split"]: int(row["count"])
        for row in written.groupBy("split").agg(F.count("*").alias("count")).collect()
    }
    total = int(written.count())
    elapsed = time.perf_counter() - started
    return {
        "job": "extract_features",
        "input_rows": input_count,
        "output_rows": total,
        "per_split": per_split,
        "output": str(output),
        "seconds": round(elapsed, 3),
        "rows_per_second": round(input_count / elapsed, 2) if elapsed > 0 else 0.0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, help="frame index JSONL")
    parser.add_argument("--output", required=True, help="Parquet output directory")
    parser.add_argument("--master", default="local[2]", help="Spark master (default local[2])")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument(
        "--shuffle-partitions", type=int, default=4, help="spark.sql.shuffle.partitions"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("framelake-extract-features")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        summary = run(spark, args.frames, args.output, partitions=args.partitions)
    finally:
        spark.stop()

    print(f"extract_features rows={summary['output_rows']} splits={summary['per_split']} "
          f"seconds={summary['seconds']} throughput={summary['rows_per_second']} rows/s")
    print(f"output: {summary['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
