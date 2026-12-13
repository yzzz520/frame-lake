"""Spark job plumbing: schema contract, aggregation format, optional live run.

The pure parts (schema construction, table rendering, job loading) run everywhere.
The end-to-end job needs a JVM, so it is opt-in via ``FRAMELAKE_RUN_SPARK=1`` and
skipped otherwise — the default test run stays offline and fast, and the live run
is what produced the numbers in ``docs/benchmark.md`` §9.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from framelake.spark_support import jobs_dir, load_job

RUN_SPARK = os.environ.get("FRAMELAKE_RUN_SPARK") == "1"
HAS_JAVA = shutil.which("java") is not None


def _has_pyspark() -> bool:
    try:
        import pyspark  # noqa: F401
    except Exception:  # pragma: no cover - optional extra
        return False
    return True


def test_jobs_directory_is_discoverable() -> None:
    directory = jobs_dir()
    assert (directory / "extract_features.py").exists()
    assert (directory / "warehouse_stats.py").exists()


def test_extract_features_schema_matches_feature_columns() -> None:
    pytest.importorskip("pyspark")
    job = load_job("extract_features")
    input_schema, output_schema = job.build_schemas()

    from framelake.feature_store import FEATURE_COLUMNS

    assert [field.name for field in output_schema.fields] == [
        name for name, _kind in FEATURE_COLUMNS
    ]
    assert {"frame_id", "split", "path", "phash"} <= {f.name for f in input_schema.fields}
    # frame_id and split are the partition/identity columns: not nullable
    nullable = {field.name: field.nullable for field in output_schema.fields}
    assert nullable["frame_id"] is False and nullable["split"] is False


def test_extract_features_rejects_bad_inputs(tmp_path: Path) -> None:
    job = load_job("extract_features")
    with pytest.raises(ValueError):
        job.run(spark=None, frames_path="unused.jsonl", output="unused", partitions=0)
    with pytest.raises(FileNotFoundError):
        job.run(spark=None, frames_path=tmp_path / "missing.jsonl", output="unused")


def test_warehouse_stats_format_table() -> None:
    job = load_job("warehouse_stats")
    rows = [
        {
            "split": "train",
            "label": "pano",
            "dimension_bucket": "256-511",
            "items": 21,
            "brightness_mean": 94.5,
            "brightness_std": 0.9,
            "blur_p50": 139.9,
            "blur_p95": 164.1,
            "label_share_in_split": 0.156,
            "decode_errors": 0,
        },
        {
            "split": "val",
            "label": "night",
            "dimension_bucket": "256-511",
            "items": 2,
            "brightness_mean": 82.1,
            "brightness_std": 0.3,
            "blur_p50": 106.0,
            "blur_p95": 119.6,
            "label_share_in_split": 0.087,
            "decode_errors": 0,
        },
    ]
    table = job.format_table(rows)
    lines = table.splitlines()
    assert len(lines) == 2 + len(rows)
    assert "split" in lines[0] and "blur_p50" in lines[0]
    assert "train" in lines[2] and "94.5" in lines[2]
    assert job.format_table([]) == "(no rows)"
    # truncation is announced rather than silent
    many = rows * 3
    assert "more rows" in job.format_table(many, limit=2)


def test_warehouse_stats_rejects_missing_input(tmp_path: Path) -> None:
    job = load_job("warehouse_stats")
    with pytest.raises(FileNotFoundError):
        job.run(spark=None, features_path=tmp_path / "nope", output="unused")


@pytest.mark.skipif(not RUN_SPARK, reason="set FRAMELAKE_RUN_SPARK=1 to run the live Spark job")
@pytest.mark.skipif(not HAS_JAVA, reason="no java on PATH")
def test_spark_end_to_end(tmp_path: Path, session) -> None:
    """Live job: build a tiny version, extract features, aggregate, read back."""
    pytest.importorskip("pyspark")
    from framelake.spark_support import ensure_version_and_index, start_spark

    version_id, count, index_path = ensure_version_and_index(
        session, n=24, seed=3, workdir=tmp_path / "spark"
    )
    assert count > 0 and index_path.exists()

    spark = start_spark(master="local[2]", app_name="framelake-test")
    try:
        extract = load_job("extract_features")
        features_dir = tmp_path / "features"
        summary = extract.run(spark, index_path, features_dir, partitions=2)
        assert summary["output_rows"] == count
        assert set(summary["per_split"]) <= {"train", "val", "test"}

        warehouse = load_job("warehouse_stats")
        stats_dir = tmp_path / "stats"
        stats = warehouse.run(spark, features_dir, stats_dir)
        assert stats["group_rows"] > 0
        assert stats["feature_rows"] == count

        frame = spark.read.parquet(str(features_dir))
        assert frame.count() == count
        assert {"brightness", "blur_score", "nibble_0", "dimension_bucket"} <= set(
            frame.columns
        )
    finally:
        spark.stop()
