"""Pure feature definitions used by the Spark jobs (no JVM needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from framelake.feature_store import (
    DIMENSION_BUCKETS,
    FEATURE_COLUMNS,
    NIBBLE_COLUMNS,
    compute_frame_features,
    dimension_bucket,
    nibble_counts,
    process_index_row,
)


def test_dimension_bucket_boundaries() -> None:
    assert dimension_bucket(120, 90) == "<256"
    assert dimension_bucket(400, 300) == "256-511"
    assert dimension_bucket(1024, 768) == "512-1023"
    assert dimension_bucket(2048, 1536) == "1024-2047"
    assert dimension_bucket(4096, 3072) == ">=2048"
    # bucketing uses the short side: a 4000x300 strip is limited by 300
    assert dimension_bucket(4000, 300) == "256-511"
    # 320x240 is *not* 256-511: the short side is 240
    assert dimension_bucket(320, 240) == "<256"


def test_dimension_buckets_are_exhaustive() -> None:
    assert len(DIMENSION_BUCKETS) == 5
    for width, height in [(10, 10), (300, 300), (800, 800), (1500, 1500), (3000, 3000)]:
        assert dimension_bucket(width, height) in DIMENSION_BUCKETS


def test_nibble_counts() -> None:
    assert nibble_counts("0123456789abcdef") == [1] * 16
    assert nibble_counts("00000000000000ff") == [14] + [0] * 14 + [2]
    assert nibble_counts("") == [0] * 16
    # invalid characters are skipped rather than raising
    assert nibble_counts("zzzz000000000000") == [12] + [0] * 15


def test_compute_features_on_a_real_image(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "feat.png", size=(320, 240), color=(120, 140, 160), noise=55.0)
    features = compute_frame_features(path, phash="0123456789abcdef")
    assert features.error is None
    assert 80 < features.brightness < 200
    assert features.blur_score > 50
    assert 0.0 <= features.sharpness_score <= 1.0
    assert 0.0 <= features.exposure_score <= 1.0
    assert features.aspect_ratio == pytest.approx(320 / 240)
    assert features.dimension_bucket == "<256"  # short side is 240
    assert sum(features.nibble_counts) == 16


def test_compute_features_records_decode_failure(tmp_path: Path) -> None:
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    features = compute_frame_features(bad, width=384, height=288, phash="0" * 16)
    assert features.error is not None and "UnidentifiedImageError" in features.error
    assert features.dimension_bucket == "256-511"  # catalog dimensions still used
    assert features.brightness == 0.0

def test_feature_columns_cover_every_nibble() -> None:
    names = [name for name, _kind in FEATURE_COLUMNS]
    assert names[:3] == ["frame_id", "split", "group_id"]
    assert "brightness" in names and "dimension_bucket" in names
    assert all(name in names for name in NIBBLE_COLUMNS)
    assert set(kind for _name, kind in FEATURE_COLUMNS) == {"int", "double", "str"}
    # every column appears once, in a stable order
    assert len(names) == len(set(names))


def test_process_index_row_matches_column_order(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "row.png", color=(90, 120, 150), noise=40.0)
    row = {
        "frame_id": 7,
        "asset_id": 3,
        "split": "train",
        "group_id": "g00001",
        "label": "pano",
        "quality_bucket": "A",
        "phash": "89abcdef01234567",
        "path": str(path),
        "width": 384,
        "height": 288,
    }
    values = process_index_row(row)
    assert len(values) == len(FEATURE_COLUMNS)
    assert values[0] == 7 and values[1] == "train" and values[2] == "g00001"
    by_name = dict(zip([name for name, _ in FEATURE_COLUMNS], values))
    assert by_name["label"] == "pano"
    assert by_name["error"] is None
    assert sum(by_name[name] for name in NIBBLE_COLUMNS) == 16


def test_process_index_row_tolerates_missing_optional_fields(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "row2.png", color=(20, 60, 90), noise=30.0)
    values = process_index_row(
        {
            "frame_id": 1,
            "asset_id": 1,
            "split": "val",
            "group_id": None,
            "label": None,
            "quality_bucket": None,
            "phash": None,
            "path": str(path),
            "width": None,
            "height": None,
        }
    )
    by_name = dict(zip([name for name, _ in FEATURE_COLUMNS], values))
    assert by_name["group_id"] == ""
    assert by_name["label"] == "unknown"
    assert by_name["quality_bucket"] == "B"
    # width/height fall back to the decoded shape
    assert by_name["width"] == 384 and by_name["height"] == 288
