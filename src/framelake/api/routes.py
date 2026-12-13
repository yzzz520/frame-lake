"""HTTP routes.

Every route is a thin adapter: validate → call a pipeline/service function →
serialise.  The response models are declared so ``/docs`` is usable and the test
suite exercises real schemas rather than bare dicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from framelake.api.app import get_db
from framelake.db.models import (
    Asset,
    AssetMeta,
    Dataset,
    DatasetVersion,
    DriftReport,
    Frame,
)
from framelake.ingest.scanner import ingest_file
from framelake.lineage.graph import both_directions
from framelake.pipeline import (
    dataset_summary,
    drift_between_versions,
    materialize_version,
    quality_summary,
)
from framelake.version.freeze import ensure_dataset
from framelake.version.manifest import MANIFEST_NAME

router = APIRouter()


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list, description="Local file paths to ingest")
    directory: str | None = Field(default=None, description="Optional directory to ingest")


class IngestItem(BaseModel):
    path: str
    status: str
    asset_id: int | None = None
    frames: int = 0
    detail: str | None = None


class IngestResponse(BaseModel):
    inserted: int
    duplicates: int
    errors: int
    frames: int
    items: list[IngestItem]


class AssetOut(BaseModel):
    asset_id: int
    uri: str
    sha256: str
    media_type: str
    bytes: int
    width: int | None = None
    height: int | None = None
    probe_status: str | None = None
    frames: int = 0


class AssetPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[AssetOut]


class DatasetCreate(BaseModel):
    name: str
    task_type: str = "scene"
    owner: str | None = None
    description: str | None = None


class DatasetOut(BaseModel):
    dataset_id: int
    name: str
    task_type: str
    owner: str | None
    versions: list[dict[str, Any]]


class VersionCreate(BaseModel):
    semver: str | None = None
    since_frame_id: int | None = Field(
        default=None, description="Only split frames newer than this id (batch scoping)"
    )
    ratios: dict[str, float] | None = None
    seed: int | None = None
    strategy: Literal["group", "naive"] = "group"


class VersionOut(BaseModel):
    version_id: int
    dataset_id: int
    semver: str
    manifest_hash: str
    manifest_path: str
    item_count: int
    per_split: dict[str, int]
    created: bool
    verified: bool
    split: dict[str, Any]
    leakage: dict[str, Any]


class ManifestOut(BaseModel):
    version_id: int
    manifest_hash: str
    manifest_path: str
    item_count: int
    shards: list[dict[str, Any]]
    sample: list[dict[str, Any]]
    verified: bool


class LineageOut(BaseModel):
    root: dict[str, str]
    upstream: dict[str, Any]
    downstream: dict[str, Any]


class DriftOut(BaseModel):
    version_id: int
    baseline_version_id: int
    overall: str
    features: list[dict[str, Any]]
    insufficient: list[str]


class QualitySummaryOut(BaseModel):
    frames_scored: int
    by_gate: dict[str, int]
    buckets: dict[str, int]
    reason_counts: dict[str, int]
    score_mean: float
    score_min: float
    score_max: float


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------
@router.post("/assets/ingest", response_model=IngestResponse, tags=["assets"])
def ingest_assets(payload: IngestRequest, db: Session = Depends(get_db)) -> IngestResponse:
    paths = list(payload.paths)
    if payload.directory:
        directory = Path(payload.directory)
        if not directory.is_dir():
            raise HTTPException(status_code=400, detail=f"not a directory: {directory}")
        paths.extend(
            str(p)
            for p in sorted(directory.iterdir())
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        )
    if not paths:
        raise HTTPException(status_code=400, detail="no input paths")

    response = IngestResponse(inserted=0, duplicates=0, errors=0, frames=0, items=[])
    for raw in paths:
        result = ingest_file(db, raw)
        if result.status == "inserted":
            response.inserted += 1
            response.frames += result.frames
        elif result.status == "duplicate":
            response.duplicates += 1
        else:
            response.errors += 1
        response.items.append(
            IngestItem(
                path=raw,
                status=result.status,
                asset_id=result.asset_id,
                frames=result.frames,
                detail=result.detail,
            )
        )
    db.flush()
    return response


@router.get("/assets", response_model=AssetPage, tags=["assets"])
def list_assets(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    media_type: str | None = None,
    db: Session = Depends(get_db),
) -> AssetPage:
    stmt = select(Asset).order_by(Asset.id)
    count_stmt = select(func.count(Asset.id))
    if media_type:
        stmt = stmt.where(Asset.media_type == media_type)
        count_stmt = count_stmt.where(Asset.media_type == media_type)
    total = int(db.execute(count_stmt).scalar() or 0)
    rows = list(db.execute(stmt.limit(limit).offset(offset)).scalars())
    frame_counts = {
        int(asset_id): int(count)
        for asset_id, count in db.execute(
            select(Frame.asset_id, func.count(Frame.id)).group_by(Frame.asset_id)
        ).all()
    }
    items = [
        AssetOut(
            asset_id=asset.id,
            uri=asset.uri,
            sha256=asset.sha256,
            media_type=asset.media_type,
            bytes=int(asset.bytes),
            width=asset.meta.width if asset.meta else None,
            height=asset.meta.height if asset.meta else None,
            probe_status=asset.meta.probe_status if asset.meta else None,
            frames=frame_counts.get(asset.id, 0),
        )
        for asset in rows
    ]
    return AssetPage(total=total, limit=limit, offset=offset, items=items)


# ---------------------------------------------------------------------------
# datasets / versions
# ---------------------------------------------------------------------------
@router.post("/datasets", response_model=DatasetOut, tags=["datasets"])
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)) -> DatasetOut:
    dataset = ensure_dataset(db, payload.name, payload.task_type, payload.owner)
    if payload.description:
        dataset.description = payload.description
    db.flush()
    summary = dataset_summary(db, dataset.id)
    return DatasetOut(
        dataset_id=dataset.id,
        name=dataset.name,
        task_type=dataset.task_type,
        owner=dataset.owner,
        versions=summary["versions"],
    )


@router.get("/datasets", tags=["datasets"])
def list_datasets(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = list(db.execute(select(Dataset).order_by(Dataset.id)).scalars())
    return [
        {
            "dataset_id": d.id,
            "name": d.name,
            "task_type": d.task_type,
            "versions": int(
                db.execute(
                    select(func.count(DatasetVersion.id)).where(
                        DatasetVersion.dataset_id == d.id
                    )
                ).scalar()
                or 0
            ),
        }
        for d in rows
    ]


@router.post("/datasets/{dataset_id}/versions", response_model=VersionOut, tags=["datasets"])
def create_version(
    dataset_id: int, payload: VersionCreate, db: Session = Depends(get_db)
) -> VersionOut:
    if db.get(Dataset, dataset_id) is None:
        raise HTTPException(status_code=404, detail=f"dataset {dataset_id} not found")
    frame_ids = None
    if payload.since_frame_id is not None:
        from framelake.pipeline import frame_ids_since

        frame_ids = frame_ids_since(db, payload.since_frame_id)
    try:
        result = materialize_version(
            db,
            dataset_id,
            frame_ids=frame_ids,
            ratios=payload.ratios,
            seed=payload.seed,
            strategy=payload.strategy,
            semver=payload.semver,
            created_by="api",
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    frozen = result["freeze"]
    return VersionOut(
        version_id=frozen["version_id"],
        dataset_id=frozen["dataset_id"],
        semver=frozen["semver"],
        manifest_hash=frozen["manifest_hash"],
        manifest_path=frozen["manifest_path"],
        item_count=frozen["item_count"],
        per_split=frozen["per_split"],
        created=frozen["created"],
        verified=frozen["verified"],
        split=result["split"],
        leakage=result["leakage"],
    )


@router.get("/versions/{version_id}/manifest", response_model=ManifestOut, tags=["datasets"])
def get_manifest(
    version_id: int,
    sample: int = Query(default=10, ge=0, le=200),
    db: Session = Depends(get_db),
) -> ManifestOut:
    version = db.get(DatasetVersion, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail=f"version {version_id} not found")
    manifest_dir = Path(version.manifest_uri or "")
    if not manifest_dir.exists():
        raise HTTPException(status_code=410, detail="manifest files are no longer on disk")
    doc = json.loads((manifest_dir / MANIFEST_NAME).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for shard in doc.get("shards", []):
        if len(rows) >= sample:
            break
        path = manifest_dir / str(shard["file"])
        if not path.exists() or not path.name.endswith(".jsonl"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if len(rows) >= sample:
                break
            if line.strip():
                rows.append(json.loads(line))

    from framelake.version.manifest import verify_export

    verification = verify_export(manifest_dir, version.manifest_hash)
    return ManifestOut(
        version_id=version.id,
        manifest_hash=version.manifest_hash or "",
        manifest_path=str(manifest_dir),
        item_count=version.item_count,
        shards=doc.get("shards", []),
        sample=rows,
        verified=verification.ok,
    )


# ---------------------------------------------------------------------------
# lineage / drift / quality
# ---------------------------------------------------------------------------
@router.get("/lineage/{node_type}/{node_id}", response_model=LineageOut, tags=["lineage"])
def get_lineage(
    node_type: str,
    node_id: str,
    depth: int | None = Query(default=None, ge=0, le=20),
    db: Session = Depends(get_db),
) -> LineageOut:
    payload = both_directions(db, node_type, node_id, depth=depth)
    return LineageOut(**payload)


@router.get("/drift/{version_id}", response_model=DriftOut, tags=["drift"])
def get_drift(
    version_id: int,
    baseline_version_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DriftOut:
    version = db.get(DatasetVersion, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail=f"version {version_id} not found")
    baseline = baseline_version_id
    if baseline is None:
        baseline = db.execute(
            select(DatasetVersion.id)
            .where(
                DatasetVersion.dataset_id == version.dataset_id,
                DatasetVersion.id < version.id,
                DatasetVersion.frozen_at.is_not(None),
            )
            .order_by(DatasetVersion.id.desc())
        ).scalars().first()
    if baseline is None:
        raise HTTPException(
            status_code=409, detail="no frozen baseline version available for comparison"
        )
    verdict = drift_between_versions(db, int(baseline), version_id)
    return DriftOut(
        version_id=version_id,
        baseline_version_id=int(baseline),
        overall=verdict.overall,
        features=[f.as_dict() for f in verdict.features],
        insufficient=verdict.insufficient,
    )


@router.get("/drift/{version_id}/reports", tags=["drift"])
def get_drift_reports(version_id: int, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = list(
        db.execute(
            select(DriftReport)
            .where(DriftReport.version_id == version_id)
            .order_by(DriftReport.feature)
        ).scalars()
    )
    return [
        {
            "feature": row.feature,
            "statistic": row.statistic,
            "value": round(float(row.value), 6),
            "threshold": row.threshold,
            "verdict": row.verdict,
            "n_baseline": row.n_baseline,
            "n_current": row.n_current,
        }
        for row in rows
    ]


@router.get("/quality/summary", response_model=QualitySummaryOut, tags=["quality"])
def get_quality_summary(db: Session = Depends(get_db)) -> QualitySummaryOut:
    return QualitySummaryOut(**quality_summary(db))


@router.get("/assets/{asset_id}/meta", tags=["assets"])
def get_asset_meta(asset_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    meta = db.get(AssetMeta, asset_id)
    asset = db.get(Asset, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"asset {asset_id} not found")
    return {
        "asset_id": asset.id,
        "uri": asset.uri,
        "sha256": asset.sha256,
        "media_type": asset.media_type,
        "bytes": int(asset.bytes),
        "width": meta.width if meta else None,
        "height": meta.height if meta else None,
        "duration_ms": meta.duration_ms if meta else None,
        "fps": meta.fps if meta else None,
        "device_model": meta.device_model if meta else None,
        "shot_at": meta.shot_at.isoformat() if meta and meta.shot_at else None,
        "probe_status": meta.probe_status if meta else None,
        "probe_detail": meta.probe_detail if meta else None,
    }
