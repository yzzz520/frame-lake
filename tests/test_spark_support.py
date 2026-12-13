"""Frame-index export and dataset preparation for the Spark jobs."""

from __future__ import annotations

import json
from pathlib import Path

from framelake.spark_support import (
    ensure_version_and_index,
    frame_index_rows,
    latest_frozen_version,
    write_frame_index,
)


def _build_small_catalog(session, make_image, tmp_path: Path) -> int:
    from framelake.dedup.cluster import run_dedup
    from framelake.ingest.scanner import ingest_file
    from framelake.pipeline import materialize_version
    from framelake.quality.gate import run_quality_gate
    from framelake.version.freeze import ensure_dataset

    for index in range(5):
        ingest_file(
            session,
            make_image(
                tmp_path / "media",
                f"f{index}.png",
                seed=index,
                color=(30 + 30 * index, 110, 170),
                noise=55.0,
            ),
        )
    run_quality_gate(session)
    run_dedup(session)
    dataset = ensure_dataset(session, "spark-test")
    frozen = materialize_version(session, dataset.id, seed=3)
    return int(frozen["freeze"]["version_id"])


def test_frame_index_rows_carry_spark_columns(session, make_image, tmp_path: Path) -> None:
    version_id = _build_small_catalog(session, make_image, tmp_path)
    rows = frame_index_rows(session, version_id)
    assert len(rows) == 5
    first = rows[0]
    assert first.frame_id > 0 and first.asset_id > 0
    assert first.split in {"train", "val", "test"}
    assert first.path and Path(first.path).exists()
    assert len(first.phash) == 16
    assert first.width == 384 and first.height == 288
    assert set(first.as_dict()) == {
        "frame_id",
        "asset_id",
        "split",
        "group_id",
        "label",
        "quality_bucket",
        "phash",
        "path",
        "width",
        "height",
    }


def test_write_frame_index_is_jsonl(session, make_image, tmp_path: Path) -> None:
    version_id = _build_small_catalog(session, make_image, tmp_path)
    target = tmp_path / "staging" / "frames.jsonl"
    count = write_frame_index(session, version_id, target)
    assert count == 5
    lines = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 5
    for line in lines:
        payload = json.loads(line)
        assert {"frame_id", "split", "path", "phash"} <= set(payload)


def test_latest_frozen_version_is_none_on_empty_catalog(session) -> None:
    assert latest_frozen_version(session) is None


def test_ensure_version_and_index_builds_when_missing(session, tmp_path: Path) -> None:
    version_id, count, index_path = ensure_version_and_index(
        session, n=12, seed=5, workdir=tmp_path / "spark"
    )
    assert version_id > 0
    assert count > 0 and index_path.exists()
    assert index_path.name == f"frames_v{version_id}.jsonl"

    # second call reuses the frozen version instead of building another one
    again_id, again_count, _ = ensure_version_and_index(
        session, n=12, seed=5, workdir=tmp_path / "spark"
    )
    assert again_id == version_id
    assert again_count == count
