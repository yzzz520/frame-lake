"""Exporting a frozen version for training consumption.

An export is a *copy* of the frozen manifest plus (optionally) the media files,
so a trainer can consume it without touching the platform database.  The export
carries the ``manifest_hash`` of the version it came from; training code calls
``verify_export`` on startup and fails loudly when the bytes do not match.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from framelake.db.models import Dataset, DatasetVersion, VersionItem
from framelake.version.freeze import version_items
from framelake.version.manifest import MANIFEST_NAME, VerifyResult, verify_export, write_manifest

EXPORT_META = "export.json"


@dataclass(slots=True)
class ExportResult:
    version_id: int
    out_dir: str
    manifest_hash: str
    item_count: int
    per_split: dict[str, int] = field(default_factory=dict)
    copied_files: int = 0
    copied_bytes: int = 0
    missing_media: int = 0
    verified: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "out_dir": self.out_dir,
            "manifest_hash": self.manifest_hash,
            "item_count": self.item_count,
            "per_split": self.per_split,
            "copied_files": self.copied_files,
            "copied_bytes": self.copied_bytes,
            "missing_media": self.missing_media,
            "verified": self.verified,
        }


def _rows_for_version(session: Session, version_id: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in version_items(session, version_id):
        rows.append(
            {
                "frame_id": item["frame_id"],
                "split": item["split"],
                "group_id": item["group_id"],
                "label": item["label"],
                "bucket": item["bucket"],
                "phash": item["phash"],
                "asset_id": item["asset_id"],
                "path": item["path"],
            }
        )
    return rows


def export_version(
    session: Session,
    version_id: int,
    out_dir: str | Path,
    copy_media: bool = False,
    overwrite: bool = False,
) -> ExportResult:
    """Materialise a version as JSONL shards (+ media when requested)."""
    version = session.get(DatasetVersion, version_id)
    if version is None:
        raise LookupError(f"version {version_id} not found")
    dataset = session.get(Dataset, version.dataset_id)

    root = Path(out_dir)
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(f"export directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)

    rows = _rows_for_version(session, version_id)
    items_by_split: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        items_by_split.setdefault(row["split"], []).append(row)

    # Preferred path: copy the frozen shards byte-for-byte. The export then *is*
    # the frozen artifact, so `verify_export(export_dir, version.manifest_hash)`
    # succeeds for anyone who recomputes the digest — no re-serialisation drift.
    source_dir = Path(version.manifest_uri) if version.manifest_uri else None
    copied_from_frozen = False
    if source_dir and (source_dir / MANIFEST_NAME).exists():
        for source_file in sorted(source_dir.iterdir()):
            if source_file.is_file():
                shutil.copy2(source_file, root / source_file.name)
        copied_from_frozen = True
        manifest_hash = version.manifest_hash or ""
        item_count = len(rows)
    else:
        manifest = write_manifest(
            root,
            items_by_split,
            metadata={
                "dataset": dataset.name if dataset else "",
                "semver": version.semver,
                "version_id": version.id,
                "source_manifest_hash": version.manifest_hash,
            },
        )
        manifest_hash = manifest.manifest_hash
        item_count = manifest.item_count

    copied = 0
    copied_bytes = 0
    missing = 0
    if copy_media:
        for row in rows:
            source = Path(row.get("path") or "")
            if not source or not source.exists():
                missing += 1
                continue
            target_dir = root / "media" / row["split"]
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"{row['frame_id']:08d}{source.suffix or '.bin'}"
            shutil.copy2(source, target)
            copied += 1
            copied_bytes += target.stat().st_size

    meta = {
        "version_id": version.id,
        "dataset": dataset.name if dataset else "",
        "semver": version.semver,
        "manifest_hash": manifest_hash,
        "source_manifest_hash": version.manifest_hash,
        "copied_from_frozen_manifest": copied_from_frozen,
        "item_count": item_count,
        "per_split": {split: len(items) for split, items in sorted(items_by_split.items())},
        "copy_media": copy_media,
        "media_files": copied,
    }
    (root / EXPORT_META).write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    verification = verify_export(root, manifest_hash, ignore=(EXPORT_META,))
    return ExportResult(
        version_id=version.id,
        out_dir=str(root),
        manifest_hash=manifest_hash,
        item_count=item_count,
        per_split=meta["per_split"],
        copied_files=copied,
        copied_bytes=copied_bytes,
        missing_media=missing,
        verified=verification.ok,
    )


def verify_export_dir(
    out_dir: str | Path, expected_hash: str | None = None
) -> VerifyResult:
    """Thin alias so callers do not have to import two modules."""
    return verify_export(out_dir, expected_hash, ignore=(EXPORT_META,))


def read_export_meta(out_dir: str | Path) -> dict[str, Any]:
    path = Path(out_dir) / EXPORT_META
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def export_index(session: Session, version_id: int) -> dict[str, int]:
    """Per-split item counts straight from the DB (cheap UI summary)."""
    counts: dict[str, int] = {}
    for (split,) in session.execute(
        select(VersionItem.split).where(VersionItem.version_id == version_id)
    ).all():
        counts[str(split)] = counts.get(str(split), 0) + 1
    return counts


def manifest_files(out_dir: str | Path) -> Sequence[str]:
    root = Path(out_dir)
    return sorted(str(p.name) for p in root.glob("*.jsonl")) + (
        [MANIFEST_NAME] if (root / MANIFEST_NAME).exists() else []
    )
