"""Freezing a dataset version.

Freeze means three things happen atomically from the caller's point of view:

1. a ``split_spec`` row records *how* the split was produced (strategy, seed,
   ratios, threshold) — without it the version is not reproducible;
2. JSONL shards plus ``manifest.json`` are written to disk and their digest is
   pinned on the version row;
3. ``frozen_at`` is set, after which the version is append-only.

Repeating the same freeze (same dataset + semver) returns the existing row and
the digest already on disk — no duplicate rows, no rewritten manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from framelake.config import get_settings
from framelake.db.models import (
    Asset,
    Dataset,
    DatasetVersion,
    Frame,
    SplitSpec,
    VersionItem,
    utcnow,
)
from framelake.lineage.graph import add_edge
from framelake.version.manifest import ManifestInfo, verify_export, write_manifest


@dataclass(slots=True)
class FreezeResult:
    version_id: int
    dataset_id: int
    semver: str
    created: bool
    manifest_hash: str
    manifest_path: str
    item_count: int
    total_bytes: int
    per_split: dict[str, int] = field(default_factory=dict)
    verified: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "dataset_id": self.dataset_id,
            "semver": self.semver,
            "created": self.created,
            "manifest_hash": self.manifest_hash,
            "manifest_path": self.manifest_path,
            "item_count": self.item_count,
            "total_bytes": self.total_bytes,
            "per_split": self.per_split,
            "verified": self.verified,
        }


def next_semver(session: Session, dataset_id: int) -> str:
    """Bump the highest existing patch version (``0.1.0`` → ``0.1.1``)."""
    semvers = [
        str(v)
        for v in session.execute(
            select(DatasetVersion.semver).where(DatasetVersion.dataset_id == dataset_id)
        ).scalars()
    ]
    best = (0, 0, 0)
    for text in semvers:
        parts = []
        for chunk in text.split(".")[:3]:
            try:
                parts.append(int(chunk))
            except ValueError:
                parts.append(0)
        while len(parts) < 3:
            parts.append(0)
        best = max(best, tuple(parts))  # type: ignore[assignment]
    if best == (0, 0, 0) and not semvers:
        return "0.1.0"
    return f"{best[0]}.{best[1]}.{best[2] + 1}"


def _manifest_dir(dataset: Dataset, semver: str) -> Path:
    cfg = get_settings()
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in dataset.name)
    return cfg.versions_dir / safe / semver


def freeze_version(
    session: Session,
    dataset_id: int,
    items: Sequence[Mapping[str, Any]],
    semver: str | None = None,
    ratios: Mapping[str, float] | None = None,
    seed: int = 20240517,
    strategy: str = "group",
    phash_threshold: int = 6,
    stratify_keys: Sequence[str] = ("label", "bucket"),
    group_key: str = "group_id",
    created_by: str = "system",
    run_id: str | None = None,
    manifests_dir: str | Path | None = None,
) -> FreezeResult:
    """Freeze ``items`` into ``dataset_id`` as ``semver`` (idempotent).

    ``items`` entries need at least ``frame_id``, ``split`` and ``group_id``;
    ``label``, ``bucket`` and ``asset_bytes`` are used when present.
    """
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise LookupError(f"dataset {dataset_id} not found")

    version_semver = semver or next_semver(session, dataset_id)
    existing = session.execute(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset_id, DatasetVersion.semver == version_semver
        )
    ).scalar_one_or_none()

    if existing is not None and existing.frozen_at is not None:
        manifest_path = Path(existing.manifest_uri or "")
        verified = bool(existing.manifest_hash) and manifest_path.exists() and verify_export(
            manifest_path, existing.manifest_hash
        ).ok
        per_split = {
            split: count
            for split, count in session.execute(
                select(VersionItem.split, func.count(VersionItem.id))
                .where(VersionItem.version_id == existing.id)
                .group_by(VersionItem.split)
            ).all()
        }
        return FreezeResult(
            version_id=existing.id,
            dataset_id=dataset_id,
            semver=version_semver,
            created=False,
            manifest_hash=existing.manifest_hash or "",
            manifest_path=str(manifest_path) if existing.manifest_uri else "",
            item_count=existing.item_count,
            total_bytes=existing.total_bytes,
            per_split={str(k): int(v) for k, v in per_split.items()},
            verified=verified,
        )

    ratio_map = dict(ratios or get_settings().split_ratios)
    spec = SplitSpec(
        dataset_id=dataset_id,
        strategy=strategy,
        seed=int(seed),
        ratios=ratio_map,
        stratify_keys=list(stratify_keys),
        group_key=group_key,
    )
    session.add(spec)
    session.flush()

    rows: list[dict[str, Any]] = []
    total_bytes = 0
    for item in items:
        frame_id = int(item["frame_id"])
        rows.append(
            {
                "frame_id": frame_id,
                "split": str(item["split"]),
                "group_id": str(item.get("group_id") or f"single:{frame_id}"),
                "label": item.get("label"),
                "bucket": item.get("bucket") or "B",
            }
        )

    # total_bytes: physical bytes of the underlying media, so a version has a size
    frame_ids = [row["frame_id"] for row in rows]
    if frame_ids:
        for batch_start in range(0, len(frame_ids), 500):
            batch = frame_ids[batch_start : batch_start + 500]
            for (size,) in session.execute(
                select(Asset.bytes).join(Frame, Frame.asset_id == Asset.id).where(Frame.id.in_(batch))
            ).all():
                total_bytes += int(size or 0)

    items_by_split: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        items_by_split.setdefault(row["split"], []).append(row)

    target_dir = Path(manifests_dir) if manifests_dir else _manifest_dir(dataset, version_semver)
    manifest: ManifestInfo = write_manifest(
        target_dir,
        items_by_split,
        metadata={
            "dataset": dataset.name,
            "semver": version_semver,
            "strategy": strategy,
            "seed": int(seed),
            "ratios": ratio_map,
            "phash_threshold": phash_threshold,
            "created_by": created_by,
            "run_id": run_id,
        },
    )

    version = existing or DatasetVersion(dataset_id=dataset_id, semver=version_semver)
    version.manifest_uri = str(target_dir)
    version.manifest_hash = manifest.manifest_hash
    version.item_count = len(rows)
    version.total_bytes = total_bytes
    version.split_spec_id = spec.id
    version.created_by = created_by
    if version.id is None:
        session.add(version)
    session.flush()

    if existing is not None:
        session.query(VersionItem).filter(VersionItem.version_id == version.id).delete()
    for row in rows:
        session.add(
            VersionItem(
                version_id=version.id,
                frame_id=row["frame_id"],
                split=row["split"],
                group_id=row["group_id"],
                label_ref=row.get("label"),
                quality_bucket=str(row.get("bucket") or "B"),
            )
        )

    version.frozen_at = utcnow()
    session.flush()

    add_edge(
        session,
        "dataset",
        dataset_id,
        "dataset_version",
        version.id,
        transform="freeze",
        run_id=run_id,
    )
    for row in rows:
        add_edge(
            session,
            "frame",
            row["frame_id"],
            "dataset_version",
            version.id,
            transform=f"split:{row['split']}",
            run_id=run_id,
        )
    session.flush()

    verification = verify_export(target_dir, manifest.manifest_hash)
    return FreezeResult(
        version_id=version.id,
        dataset_id=dataset_id,
        semver=version_semver,
        created=existing is None,
        manifest_hash=manifest.manifest_hash,
        manifest_path=str(target_dir),
        item_count=len(rows),
        total_bytes=total_bytes,
        per_split={k: len(v) for k, v in sorted(items_by_split.items())},
        verified=verification.ok,
    )


def version_items(session: Session, version_id: int) -> list[dict[str, Any]]:
    """Join version items with frame/quality/label data for reporting."""
    stmt = (
        select(
            VersionItem.frame_id,
            VersionItem.split,
            VersionItem.group_id,
            VersionItem.label_ref,
            VersionItem.quality_bucket,
            Frame.phash,
            Frame.path,
            Frame.asset_id,
        )
        .join(Frame, Frame.id == VersionItem.frame_id)
        .where(VersionItem.version_id == version_id)
        .order_by(VersionItem.frame_id)
    )
    return [
        {
            "frame_id": row.frame_id,
            "split": row.split,
            "group_id": row.group_id,
            "label": row.label_ref,
            "bucket": row.quality_bucket,
            "phash": row.phash,
            "path": row.path,
            "asset_id": row.asset_id,
        }
        for row in session.execute(stmt).all()
    ]


def ensure_dataset(
    session: Session, name: str, task_type: str = "scene", owner: str | None = None
) -> Dataset:
    dataset = session.execute(select(Dataset).where(Dataset.name == name)).scalar_one_or_none()
    if dataset is not None:
        return dataset
    dataset = Dataset(name=name, task_type=task_type, owner=owner)
    session.add(dataset)
    session.flush()
    return dataset
