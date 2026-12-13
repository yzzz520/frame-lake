"""ORM models.

Design rules that keep the schema dialect-portable (SQLite in tests, Postgres in
``docker compose``):

* no ``JSONB`` / ``ARRAY`` / ``UUID`` / ``INET`` — only ``String``, ``Integer``,
  ``BigInteger``, ``Float``, ``Boolean``, ``DateTime``, ``JSON``, ``Text``;
* a 64-bit perceptual hash is stored as 16 hex characters (``phash``), because a
  signed BIGINT cannot hold values above ``2**63-1`` on every backend;
* embeddings/vectors live in ``JSON`` columns as plain float arrays;
* every FK has an explicit name and ``ondelete`` where it matters.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Declarative base; ``create_all`` works on SQLite and PostgreSQL alike."""


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------
class Asset(Base):
    """One physical piece of media, addressed by the SHA-256 of its bytes.

    ``sha256`` is UNIQUE: re-ingesting the same file is a no-op, which is what
    gives the ingest path its idempotency guarantee.
    """

    __tablename__ = "asset"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    uri: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    media_type: Mapped[str] = mapped_column(String(32), nullable=False, default="image")
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    mtime_ns: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    meta: Mapped["AssetMeta | None"] = relationship(
        back_populates="asset", uselist=False, cascade="all, delete-orphan"
    )
    frames: Mapped[list["Frame"]] = relationship(
        back_populates="asset", cascade="all, delete-orphan"
    )


class AssetMeta(Base):
    """Probe output for an asset (image via Pillow, video via ffprobe)."""

    __tablename__ = "asset_meta"

    asset_id: Mapped[int] = mapped_column(
        ForeignKey("asset.id", ondelete="CASCADE"), primary_key=True
    )
    width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    bitrate: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    color_space: Mapped[str | None] = mapped_column(String(64), nullable=True)
    device_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    shot_at: Mapped[_dt.datetime | None] = mapped_column(DateTime, nullable=True)
    frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # "ok" | "unavailable" | "error" — ffprobe degradation is recorded, not raised.
    probe_status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")
    probe_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    exif: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    asset: Mapped["Asset"] = relationship(back_populates="meta")


class Frame(Base):
    """A training sample extracted from an asset.

    For an image asset there is exactly one frame at ``ts_ms = 0``; videos emit
    keyframes.  ``group_id`` is filled by the dedup stage: every frame that is
    (transitively) a near-duplicate of another shares one group id, and a group
    never straddles a split boundary.
    """

    __tablename__ = "frame"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[int] = mapped_column(
        ForeignKey("asset.id", ondelete="CASCADE"), nullable=False
    )
    ts_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    # Local path of the decodable sample: the asset itself for images, the
    # extracted keyframe for video.
    path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    # 64-bit pHash rendered as 16 lowercase hex chars (portable across backends).
    phash: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # float[] embedding stored as JSON (no pgvector dependency).
    # 64-dim low-frequency DCT descriptor (float array). Not a learned embedding:
    # it is derived from the same 8x8 DCT corner as the pHash and is the second
    # dedup signal (see framelake/dedup/descriptor.py).
    descriptor: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    blur_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    exposure_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    group_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_group_rep: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    asset: Mapped["Asset"] = relationship(back_populates="frames")
    quality: Mapped["QualityReport | None"] = relationship(
        back_populates="frame", uselist=False, cascade="all, delete-orphan"
    )
    labels: Mapped[list["Label"]] = relationship(
        back_populates="frame", cascade="all, delete-orphan"
    )

    __table_args__ = (
        UniqueConstraint("asset_id", "ts_ms", name="uq_frame_asset_ts"),
        Index("ix_frame_group", "group_id"),
        Index("ix_frame_phash", "phash"),
    )


# ---------------------------------------------------------------------------
# quality / labels
# ---------------------------------------------------------------------------
class QualityReport(Base):
    __tablename__ = "quality_report"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(
        ForeignKey("frame.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    score: Mapped[float] = mapped_column(Float, nullable=False)
    gate: Mapped[str] = mapped_column(String(16), nullable=False, default="pass")
    bucket: Mapped[str] = mapped_column(String(4), nullable=False, default="B")
    reasons: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    frame: Mapped["Frame"] = relationship(back_populates="quality")


class Label(Base):
    __tablename__ = "label"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    frame_id: Mapped[int] = mapped_column(
        ForeignKey("frame.id", ondelete="CASCADE"), nullable=False
    )
    task: Mapped[str] = mapped_column(String(64), nullable=False, default="scene")
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="human")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    frame: Mapped["Frame"] = relationship(back_populates="labels")

    __table_args__ = (
        UniqueConstraint("frame_id", "task", name="uq_label_frame_task"),
    )


# ---------------------------------------------------------------------------
# dataset / version / split
# ---------------------------------------------------------------------------
class Dataset(Base):
    __tablename__ = "dataset"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False, default="scene")
    owner: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class SplitSpec(Base):
    __tablename__ = "split_spec"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("dataset.id", ondelete="CASCADE"), nullable=False
    )
    strategy: Mapped[str] = mapped_column(String(32), nullable=False, default="group")
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ratios: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    stratify_keys: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    group_key: Mapped[str] = mapped_column(String(32), nullable=False, default="group_id")
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )


class DatasetVersion(Base):
    """Immutable snapshot: after ``frozen_at`` is set the row and its manifest
    are append-only.  The manifest itself lives on disk (JSONL shards) and is
    identified by ``manifest_hash``."""

    __tablename__ = "dataset_version"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("dataset.id", ondelete="CASCADE"), nullable=False
    )
    semver: Mapped[str] = mapped_column(String(32), nullable=False, default="0.1.0")
    manifest_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    manifest_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    item_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    split_spec_id: Mapped[int | None] = mapped_column(
        ForeignKey("split_spec.id", ondelete="SET NULL"), nullable=True
    )
    created_by: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )
    frozen_at: Mapped[_dt.datetime | None] = mapped_column(DateTime, nullable=True)

    dataset: Mapped["Dataset"] = relationship(back_populates="versions")
    items: Mapped[list["VersionItem"]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )

    __table_args__ = (
        UniqueConstraint("dataset_id", "semver", name="uq_version_dataset_semver"),
    )


class VersionItem(Base):
    __tablename__ = "version_item"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_version.id", ondelete="CASCADE"), nullable=False
    )
    frame_id: Mapped[int] = mapped_column(
        ForeignKey("frame.id", ondelete="CASCADE"), nullable=False
    )
    split: Mapped[str] = mapped_column(String(16), nullable=False)
    group_id: Mapped[str] = mapped_column(String(32), nullable=False)
    label_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    quality_bucket: Mapped[str] = mapped_column(String(4), nullable=False, default="B")

    version: Mapped["DatasetVersion"] = relationship(back_populates="items")
    frame: Mapped["Frame"] = relationship()

    __table_args__ = (
        UniqueConstraint("version_id", "frame_id", name="uq_item_version_frame"),
        Index("ix_item_version_split", "version_id", "split"),
    )


# ---------------------------------------------------------------------------
# lineage / runs
# ---------------------------------------------------------------------------
class LineageEdge(Base):
    """A directed ``transform`` edge between two typed nodes.

    Node identity is ``(node_type, node_id)``; ids are strings so a frame, a
    dataset_version and a model_run can all live in one graph.
    """

    __tablename__ = "lineage_edge"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    src_type: Mapped[str] = mapped_column(String(32), nullable=False)
    src_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dst_type: Mapped[str] = mapped_column(String(32), nullable=False)
    dst_id: Mapped[str] = mapped_column(String(64), nullable=False)
    transform: Mapped[str] = mapped_column(String(64), nullable=False, default="derive")
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    __table_args__ = (
        UniqueConstraint(
            "src_type", "src_id", "dst_type", "dst_id", "transform", "run_id",
            name="uq_lineage_edge",
        ),
        Index("ix_lineage_src", "src_type", "src_id"),
        Index("ix_lineage_dst", "dst_type", "dst_id"),
    )


class Run(Base):
    __tablename__ = "run"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_uid: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    pipeline: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")
    started_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )
    finished_at: Mapped[_dt.datetime | None] = mapped_column(DateTime, nullable=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------
class DriftReport(Base):
    __tablename__ = "drift_report"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_version.id", ondelete="CASCADE"), nullable=False
    )
    feature: Mapped[str] = mapped_column(String(64), nullable=False)
    statistic: Mapped[str] = mapped_column(String(16), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")
    window: Mapped[str] = mapped_column(String(32), nullable=False, default="baseline")
    n_baseline: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_current: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[_dt.datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )

    __table_args__ = (Index("ix_drift_version", "version_id"),)
