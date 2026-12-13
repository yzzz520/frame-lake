"""PySpark job: warehouse statistics over the extracted feature Parquet.

Input
-----
The partitioned dataset written by :mod:`jobs.extract_features`
(``data/parquet/features``).

Output
------
1. A Parquet table ``--output`` with one row per
   ``(split, label, dimension_bucket)`` cell: item count, mean/std brightness,
   ``percentile_approx`` p50/p95 of the blur score, and the label's share of its
   split (``label_share_in_split``).
2. A readable table on stdout, so a reviewer can see the numbers without opening
   Parquet.

Why these aggregates: they are the three questions a data owner actually asks of a
new batch — "is it big enough", "is it sharp / exposed like the last one", and
"which classes did it shift towards". ``percentile_approx`` is used deliberately:
exact percentiles over a wide table mean a full shuffle, and the p50/p95 of a
blur measure does not need exactness.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

GROUP_COLUMNS = ["split", "label", "dimension_bucket"]


def run(spark, features_path: str | Path, output: str | Path):
    """Aggregate the feature table and write the statistics Parquet."""
    # Validation runs before the pyspark import on purpose: a bad argument should
    # raise the same error with or without the [spark] extra installed.
    started = time.perf_counter()
    features_dir = Path(features_path)
    if not features_dir.exists():
        raise FileNotFoundError(f"feature dataset not found: {features_dir}")
    features = spark.read.parquet(str(features_dir))
    row_count = features.count()
    if row_count == 0:
        raise ValueError(f"feature dataset is empty: {features_path}")

    from pyspark.sql import functions as F

    split_totals = features.groupBy("split").agg(F.count("*").alias("split_total"))

    stats = (
        features.groupBy(*GROUP_COLUMNS)
        .agg(
            F.count("*").alias("items"),
            F.round(F.avg("brightness"), 3).alias("brightness_mean"),
            F.round(F.stddev_pop("brightness"), 3).alias("brightness_std"),
            F.expr("percentile_approx(blur_score, 0.50)").alias("blur_p50"),
            F.expr("percentile_approx(blur_score, 0.95)").alias("blur_p95"),
            F.round(F.avg("sharpness_score"), 4).alias("sharpness_mean"),
            F.round(F.avg("exposure_score"), 4).alias("exposure_mean"),
            F.sum(F.when(F.col("error").isNotNull(), 1).otherwise(0)).alias("decode_errors"),
        )
        .join(split_totals, on="split", how="left")
        .withColumn(
            "label_share_in_split",
            F.round(F.col("items") / F.col("split_total"), 4),
        )
        .drop("split_total")
        .orderBy("split", F.desc("items"))
    )

    stats.write.mode("overwrite").parquet(str(output))
    collected = [row.asDict() for row in stats.collect()]
    elapsed = time.perf_counter() - started
    return {
        "job": "warehouse_stats",
        "feature_rows": row_count,
        "group_rows": len(collected),
        "rows": collected,
        "output": str(output),
        "seconds": round(elapsed, 3),
    }


def format_table(rows: list[dict], limit: int = 40) -> str:
    """Fixed-width table so the numbers are readable in a terminal."""
    if not rows:
        return "(no rows)"
    columns = [
        ("split", lambda r: str(r["split"])),
        ("label", lambda r: str(r["label"])),
        ("dim_bucket", lambda r: str(r["dimension_bucket"])),
        ("items", lambda r: str(r["items"])),
        ("bri_mean", lambda r: f"{r['brightness_mean']:.1f}"),
        ("bri_std", lambda r: f"{r['brightness_std']:.1f}"),
        ("blur_p50", lambda r: f"{r['blur_p50']:.1f}"),
        ("blur_p95", lambda r: f"{r['blur_p95']:.1f}"),
        ("share", lambda r: f"{r['label_share_in_split']:.3f}"),
        ("err", lambda r: str(r["decode_errors"])),
    ]
    body = [[render(row) for _name, render in columns] for row in rows[:limit]]
    header = [name for name, _ in columns]
    widths = [len(name) for name in header]
    for line in body:
        for index, cell in enumerate(line):
            widths[index] = max(widths[index], len(cell))
    out = ["  ".join(name.ljust(widths[i]) for i, name in enumerate(header))]
    out.append("  ".join("-" * widths[i] for i in range(len(header))))
    for line in body:
        out.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)))
    if len(rows) > limit:
        out.append(f"... {len(rows) - limit} more rows (see the Parquet output)")
    return "\n".join(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help="feature Parquet directory")
    parser.add_argument("--output", required=True, help="statistics Parquet directory")
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--shuffle-partitions", type=int, default=4)
    parser.add_argument("--limit", type=int, default=40, help="rows to print")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("framelake-warehouse-stats")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        summary = run(spark, args.features, args.output)
    finally:
        spark.stop()

    print(
        f"warehouse_stats feature_rows={summary['feature_rows']} "
        f"groups={summary['group_rows']} seconds={summary['seconds']}"
    )
    print(format_table(summary["rows"], limit=args.limit))
    print(f"output: {summary['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
