"""Immutable manifests and freeze idempotency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from framelake.version.manifest import (
    MANIFEST_NAME,
    manifest_hash_from_shards,
    read_shard,
    verify_export,
    write_manifest,
)


def _rows(split: str, count: int) -> list[dict]:
    return [
        {"frame_id": split_offset(split) + i, "split": split, "group_id": f"g{i:04d}", "label": "pano"}
        for i in range(count)
    ]


def split_offset(split: str) -> int:
    return {"train": 1, "val": 1000, "test": 2000}[split]


def test_manifest_hash_is_order_independent() -> None:
    a = manifest_hash_from_shards({"train.jsonl": "aa", "val.jsonl": "bb"})
    b = manifest_hash_from_shards({"val.jsonl": "bb", "train.jsonl": "aa"})
    assert a == b
    assert a != manifest_hash_from_shards({"train.jsonl": "aa", "val.jsonl": "cc"})


def test_write_manifest_layout_and_verification(tmp_path: Path) -> None:
    items = {"train": _rows("train", 5), "val": _rows("val", 2), "test": _rows("test", 1)}
    info = write_manifest(tmp_path / "v1", items, metadata={"dataset": "unit"})

    for split in items:
        assert (tmp_path / "v1" / f"{split}.jsonl").exists()
    manifest = json.loads((tmp_path / "v1" / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["manifest_hash"] == info.manifest_hash
    assert manifest["item_count"] == 8
    assert len(manifest["shards"]) == 3

    assert verify_export(tmp_path / "v1", info.manifest_hash).ok
    assert read_shard(tmp_path / "v1", "train")[0]["frame_id"] == 1

    # same content written twice → same digest (idempotent bytes)
    again = write_manifest(tmp_path / "v2", items, metadata={"dataset": "unit"})
    assert again.manifest_hash == info.manifest_hash


def test_verify_export_detects_tampering(tmp_path: Path) -> None:
    info = write_manifest(tmp_path / "v", {"train": _rows("train", 3)}, metadata={})
    shard = tmp_path / "v" / "train.jsonl"
    shard.write_text(shard.read_text(encoding="utf-8") + '{"frame_id": 999}\n', encoding="utf-8")

    result = verify_export(tmp_path / "v", info.manifest_hash)
    assert result.ok is False
    assert any("mismatch" in problem for problem in result.problems)
    assert result.computed != info.manifest_hash


def test_verify_export_detects_missing_and_extra_files(tmp_path: Path) -> None:
    info = write_manifest(tmp_path / "v", {"train": _rows("train", 2), "val": _rows("val", 1)}, metadata={})
    (tmp_path / "v" / "val.jsonl").unlink()
    (tmp_path / "v" / "rogue.jsonl").write_text("{}\n", encoding="utf-8")

    result = verify_export(tmp_path / "v", info.manifest_hash)
    assert result.ok is False
    assert any("missing shard" in problem for problem in result.problems)
    assert any("undeclared file" in problem for problem in result.problems)


def test_verify_export_without_manifest(tmp_path: Path) -> None:
    result = verify_export(tmp_path, "deadbeef")
    assert result.ok is False
    assert result.computed is None


def _catalog(session, make_image, tmp_path: Path) -> list[int]:
    from framelake.dedup.cluster import run_dedup
    from framelake.ingest.scanner import ingest_file
    from framelake.quality.gate import run_quality_gate

    for index in range(4):
        path = make_image(
            tmp_path / "media",
            f"img{index}.png",
            seed=index,
            color=(40 + 40 * index, 120, 160),
            noise=50.0,
        )
        ingest_file(session, path)
    run_quality_gate(session)
    run_dedup(session)

    from sqlalchemy import select

    from framelake.db.models import Frame

    return [int(fid) for (fid,) in session.execute(select(Frame.id).order_by(Frame.id)).all()]


def _items(frame_ids: list[int], session) -> list[dict]:
    from framelake.db.models import Frame

    rows = []
    for index, frame_id in enumerate(frame_ids):
        frame = session.get(Frame, frame_id)
        rows.append(
            {
                "frame_id": frame_id,
                "split": "train" if index < 2 else ("val" if index == 2 else "test"),
                "group_id": frame.group_id or f"single:{frame_id}",
                "label": "pano",
                "bucket": "A",
            }
        )
    return rows


def test_freeze_is_idempotent(session, make_image, tmp_path: Path) -> None:
    from framelake.version.freeze import ensure_dataset, freeze_version

    frame_ids = _catalog(session, make_image, tmp_path)
    dataset = ensure_dataset(session, "unit-dataset")
    items = _items(frame_ids, session)

    first = freeze_version(session, dataset.id, items, semver="0.1.0", seed=5)
    second = freeze_version(session, dataset.id, items, semver="0.1.0", seed=5)

    assert first.created is True and second.created is False
    assert second.version_id == first.version_id
    assert second.manifest_hash == first.manifest_hash
    assert second.verified is True
    assert Path(first.manifest_path).exists()
    assert (Path(first.manifest_path) / MANIFEST_NAME).exists()
    assert first.item_count == 4
    assert first.total_bytes > 0

    from sqlalchemy import func, select

    from framelake.db.models import DatasetVersion, VersionItem

    assert session.execute(select(func.count(DatasetVersion.id))).scalar() == 1
    assert session.execute(select(func.count(VersionItem.id))).scalar() == 4


def test_next_semver_increments_patch(session, make_image, tmp_path: Path) -> None:
    from framelake.version.freeze import ensure_dataset, freeze_version, next_semver

    frame_ids = _catalog(session, make_image, tmp_path)
    dataset = ensure_dataset(session, "semver-dataset")
    items = _items(frame_ids, session)

    assert next_semver(session, dataset.id) == "0.1.0"
    freeze_version(session, dataset.id, items, semver="0.1.0")
    assert next_semver(session, dataset.id) == "0.1.1"
    freeze_version(session, dataset.id, items, semver="0.1.1")
    assert next_semver(session, dataset.id) == "0.1.2"


def test_frozen_version_creates_lineage_edges(session, make_image, tmp_path: Path) -> None:
    from framelake.lineage.graph import downstream, upstream
    from framelake.version.freeze import ensure_dataset, freeze_version

    frame_ids = _catalog(session, make_image, tmp_path)
    dataset = ensure_dataset(session, "lineage-dataset")
    frozen = freeze_version(session, dataset.id, _items(frame_ids, session), semver="0.1.0")

    down = upstream(session, "dataset_version", frozen.version_id)
    assert f"dataset:{dataset.id}" in {
        f"{node['type']}:{node['id']}" for node in down.nodes
    }
    assert len([n for n in down.nodes if n["type"] == "frame"]) == 4

    per_frame = downstream(session, "frame", frame_ids[0], depth=1)
    assert any(n["type"] == "dataset_version" for n in per_frame.nodes)


def test_export_roundtrip(session, make_image, tmp_path: Path) -> None:
    from framelake.export.exporter import export_version, read_export_meta, verify_export_dir
    from framelake.version.freeze import ensure_dataset, freeze_version

    frame_ids = _catalog(session, make_image, tmp_path)
    dataset = ensure_dataset(session, "export-dataset")
    frozen = freeze_version(session, dataset.id, _items(frame_ids, session), semver="0.1.0")

    result = export_version(session, frozen.version_id, tmp_path / "out", copy_media=True)
    assert result.verified is True
    assert result.item_count == 4
    assert result.copied_files == 4
    meta = read_export_meta(tmp_path / "out")
    assert meta["source_manifest_hash"] == frozen.manifest_hash
    assert meta["copied_from_frozen_manifest"] is True
    # the export's shards are byte-identical to the frozen ones, so the frozen
    # digest verifies against the exported directory
    assert verify_export_dir(tmp_path / "out", frozen.manifest_hash).ok


def test_export_refuses_non_empty_directory(session, make_image, tmp_path: Path) -> None:
    from framelake.export.exporter import export_version
    from framelake.version.freeze import ensure_dataset, freeze_version

    frame_ids = _catalog(session, make_image, tmp_path)
    dataset = ensure_dataset(session, "export-guard")
    frozen = freeze_version(session, dataset.id, _items(frame_ids, session), semver="0.1.0")

    target = tmp_path / "occupied"
    target.mkdir()
    (target / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        export_version(session, frozen.version_id, target)
