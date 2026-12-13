"""Glue between the CLI and the PySpark jobs.

Three responsibilities, all of them plain Python so they are testable without a
JVM:

``ensure_version_and_index``
    Make sure there is a frozen version to work on (build a small dataset if the
    catalog is empty), then materialise the frame index JSONL the jobs consume.
``load_job``
    Import ``jobs/<name>.py`` by path, because ``jobs/`` is a set of runnable
    scripts rather than an installed package.
``start_spark``
    Build a local-mode ``SparkSession`` with the settings that make a laptop run
    predictable (UI off, few shuffle partitions).

Nothing here fabricates a Spark result: if the JVM cannot start, the exception
propagates and the caller reports it as unavailable.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from framelake.config import get_settings
from framelake.db.models import DatasetVersion, Frame, VersionItem


def jobs_dir() -> Path:
    """Locate the repository's ``jobs/`` directory."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "jobs",  # editable install: <repo>/src/framelake/../..
        Path.cwd() / "jobs",
    ]
    for candidate in candidates:
        if (candidate / "extract_features.py").exists():
            return candidate
    raise FileNotFoundError(
        "jobs/ not found; run from the repository root or install the project editable"
    )


def load_job(name: str) -> ModuleType:
    """Import ``jobs/<name>.py`` as a module without installing it."""
    path = jobs_dir() / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(path)
    module_name = f"framelake_jobs_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load job module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def start_spark(master: str = "local[2]", app_name: str = "framelake", shuffle_partitions: int = 4):
    """Create a SparkSession with laptop-friendly defaults.

    ``PYSPARK_PYTHON`` is pinned to the running interpreter when unset, because the
    workers otherwise pick up a different ``python`` from ``PATH`` and the UDF code
    fails to import ``framelake``.
    """
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


@dataclass(slots=True)
class IndexRow:
    frame_id: int
    asset_id: int
    split: str
    group_id: str
    label: str
    quality_bucket: str
    phash: str
    path: str
    width: int
    height: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "asset_id": self.asset_id,
            "split": self.split,
            "group_id": self.group_id,
            "label": self.label,
            "quality_bucket": self.quality_bucket,
            "phash": self.phash,
            "path": self.path,
            "width": self.width,
            "height": self.height,
        }


def frame_index_rows(session: Session, version_id: int) -> list[IndexRow]:
    """Join version items with frame/asset metadata for one frozen version."""
    from framelake.db.models import AssetMeta

    stmt = (
        select(
            VersionItem.frame_id,
            Frame.asset_id,
            VersionItem.split,
            VersionItem.group_id,
            VersionItem.label_ref,
            VersionItem.quality_bucket,
            Frame.phash,
            Frame.path,
            AssetMeta.width,
            AssetMeta.height,
        )
        .join(Frame, Frame.id == VersionItem.frame_id)
        .outerjoin(AssetMeta, AssetMeta.asset_id == Frame.asset_id)
        .where(VersionItem.version_id == version_id)
        .order_by(VersionItem.frame_id)
    )
    rows: list[IndexRow] = []
    for row in session.execute(stmt).all():
        rows.append(
            IndexRow(
                frame_id=int(row[0]),
                asset_id=int(row[1]),
                split=str(row[2]),
                group_id=str(row[3] or ""),
                label=str(row[4] or "unknown"),
                quality_bucket=str(row[5] or "B"),
                phash=str(row[6] or ""),
                path=str(row[7] or ""),
                width=int(row[8] or 0),
                height=int(row[9] or 0),
            )
        )
    return rows


def write_frame_index(session: Session, version_id: int, target: str | Path) -> int:
    """Write the frame index JSONL consumed by ``jobs/extract_features.py``."""
    rows = frame_index_rows(session, version_id)
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.as_dict(), ensure_ascii=False) + "\n")
    return len(rows)


def latest_frozen_version(session: Session) -> DatasetVersion | None:
    return session.execute(
        select(DatasetVersion)
        .where(DatasetVersion.frozen_at.is_not(None))
        .order_by(DatasetVersion.id.desc())
    ).scalars().first()


def ensure_version_and_index(
    session: Session,
    n: int = 200,
    seed: int = 7,
    workdir: str | Path | None = None,
    force: bool = False,
) -> tuple[int, int, Path]:
    """Return ``(version_id, frame_count, index_path)``, building a dataset if needed."""
    from framelake.dedup.cluster import run_dedup
    from framelake.ingest.scanner import ingest_directory
    from framelake.pipeline import attach_labels, labels_from_synth_manifest, materialize_version
    from framelake.quality.gate import run_quality_gate
    from framelake.synth import generate
    from framelake.version.freeze import ensure_dataset

    settings = get_settings()
    base = Path(workdir) if workdir else settings.workspace_dir / "spark"
    version = None if force else latest_frozen_version(session)
    if version is None:
        base.mkdir(parents=True, exist_ok=True)
        report = generate(n=n, out_dir=base / "dataset", seed=seed)
        ingest_directory(session, report.out_dir)
        attach_labels(
            session, labels_from_synth_manifest(Path(report.out_dir) / "synth_manifest.json")
        )
        run_quality_gate(session)
        run_dedup(session)
        dataset = ensure_dataset(session, "spark-bench", task_type="scene")
        frozen = materialize_version(
            session,
            dataset.id,
            seed=seed,
            strategy="group",
            created_by="spark-cli",
        )
        version = session.get(DatasetVersion, frozen["freeze"]["version_id"])

    index_path = base / f"frames_v{version.id}.jsonl"
    count = write_frame_index(session, version.id, index_path)
    return version.id, count, index_path
