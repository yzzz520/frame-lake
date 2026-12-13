"""Incremental directory scanner + the DB-writing ingest entry point.

Two responsibilities, kept in one module because the second only exists to feed
the first:

``scan_directory``
    Walk a tree, hash every file, and return only the ones whose mtime is newer
    than the watermark (``since_mtime_ns``).  Content is de-duplicated *inside*
    the scan too: two byte-identical files yield one ``ScannedFile`` plus a
    ``duplicates`` counter, which is exactly the work the ``asset.sha256`` unique
    constraint would otherwise reject row by row.

``ingest_directory`` / ``ingest_file``
    Probe + insert into ``asset`` / ``asset_meta`` / ``frame``.  Re-ingesting the
    same bytes returns ``status="duplicate"`` and writes nothing — the
    idempotency guarantee the platform promises to upstream producers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from PIL import UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from framelake.config import get_settings
from framelake.db.models import Asset, AssetMeta, Frame
from framelake.ingest.hashing import hash_file_with_size
from framelake.ingest.media import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    MediaInfo,
    extract_video_frames,
    media_type_for,
    probe_media,
)


@dataclass(slots=True)
class ScannedFile:
    path: Path
    rel_path: str
    size: int
    mtime_ns: int
    sha256: str
    media_type: str


@dataclass(slots=True)
class ScanResult:
    root: Path
    files: list[ScannedFile] = field(default_factory=list)
    watermark_before: int = 0
    watermark_after: int = 0
    seen_count: int = 0
    skipped_by_watermark: int = 0
    duplicates_in_scan: int = 0
    unsupported: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def new_count(self) -> int:
        return len(self.files)


@dataclass(slots=True)
class IngestResult:
    status: str  # "inserted" | "duplicate" | "skipped" | "error"
    asset_id: int | None = None
    sha256: str | None = None
    frames: int = 0
    media_type: str | None = None
    probe_status: str | None = None
    detail: str | None = None


def _iter_files(root: Path, suffixes: set[str], follow_symlinks: bool) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink() and not follow_symlinks:
            continue
        if suffixes and path.suffix.lower() not in suffixes:
            continue
        yield path


def scan_directory(
    root: str | Path,
    since_mtime_ns: int = 0,
    suffixes: Iterable[str] | None = None,
    follow_symlinks: bool = False,
    max_files: int | None = None,
    include_unsupported: bool = False,
) -> ScanResult:
    """Hash and filter a directory tree.

    Parameters
    ----------
    since_mtime_ns:
        Watermark from the previous run.  Files with ``mtime_ns <= watermark`` are
        counted as skipped and never hashed (that is the whole point of
        incremental ingest: no re-read of untouched media).
    suffixes:
        Explicit extension allow-list; defaults to the image+video sets.
    """
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"scan root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"scan root is not a directory: {root_path}")

    if suffixes is None:
        allowed = set(IMAGE_SUFFIXES) | set(VIDEO_SUFFIXES)
    else:
        allowed = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in suffixes}

    result = ScanResult(root=root_path, watermark_before=int(since_mtime_ns))
    seen_hashes: dict[str, Path] = {}
    watermark = int(since_mtime_ns)

    for path in _iter_files(root_path, set(), follow_symlinks):
        stat = path.stat()
        if not include_unsupported and allowed and path.suffix.lower() not in allowed:
            result.unsupported += 1
            continue
        if stat.st_mtime_ns <= since_mtime_ns:
            result.skipped_by_watermark += 1
            continue
        result.seen_count += 1
        if max_files is not None and len(result.files) >= max_files:
            break
        try:
            sha, size = hash_file_with_size(path)
        except OSError as exc:
            result.errors.append(f"{path}: {exc}")
            continue
        if sha in seen_hashes:
            result.duplicates_in_scan += 1
            result.files.append(
                ScannedFile(
                    path=path,
                    rel_path=str(path.relative_to(root_path)),
                    size=size,
                    mtime_ns=stat.st_mtime_ns,
                    sha256=sha,
                    media_type=media_type_for(path),
                )
            )
            continue
        seen_hashes[sha] = path
        result.files.append(
            ScannedFile(
                path=path,
                rel_path=str(path.relative_to(root_path)),
                size=size,
                mtime_ns=stat.st_mtime_ns,
                sha256=sha,
                media_type=media_type_for(path),
            )
        )
        watermark = max(watermark, stat.st_mtime_ns)

    result.watermark_after = watermark
    return result


def db_watermark(session: Session) -> int:
    """Highest mtime ever ingested — the durable watermark for incremental runs."""
    value = session.execute(select(Asset.mtime_ns).order_by(Asset.mtime_ns.desc())).first()
    return int(value[0]) if value and value[0] is not None else 0


# ---------------------------------------------------------------------------
# ingest into the catalog
# ---------------------------------------------------------------------------
def _insert_asset(
    session: Session,
    path: Path,
    sha256: str,
    size: int,
    mtime_ns: int,
    info: MediaInfo,
) -> Asset:
    asset = Asset(
        uri=str(path),
        sha256=sha256,
        media_type=info.media_type,
        bytes=size,
        mtime_ns=mtime_ns,
    )
    session.add(asset)
    session.flush()  # need the PK for asset_meta / frame
    asset.meta = AssetMeta(
        asset_id=asset.id,
        width=info.width,
        height=info.height,
        duration_ms=info.duration_ms,
        fps=info.fps,
        bitrate=info.bitrate,
        color_space=info.color_space,
        device_model=info.device_model,
        shot_at=info.shot_at,
        frames=info.frames,
        probe_status=info.probe_status,
        probe_detail=info.probe_detail,
        exif=info.exif or None,
    )
    return asset


def _image_frame(session: Session, asset: Asset, path: Path, sha256: str) -> Frame:
    frame = Frame(
        asset_id=asset.id, ts_ms=0, sha256=sha256, path=str(path), descriptor=None
    )
    session.add(frame)
    return frame


def _video_frames(
    session: Session, asset: Asset, path: Path, info: MediaInfo, frames_dir: Path
) -> list[Frame]:
    """Extract evenly spaced keyframes; silently produce none if ffmpeg is gone."""
    target = frames_dir / f"asset_{asset.id:06d}"
    written = extract_video_frames(
        path,
        target,
        count=8,
        ffmpeg=get_settings().ffmpeg_path,
        duration_ms=info.duration_ms or 1000,
    )
    out: list[Frame] = []
    count = len(written) or 1
    for idx, frame_path in enumerate(written):
        ts_ms = int((info.duration_ms or 1000) * (idx + 0.5) / count)
        digest = hash_file_with_size(frame_path)[0]
        frame = Frame(
            asset_id=asset.id,
            ts_ms=ts_ms,
            sha256=digest,
            path=str(frame_path),
        )
        session.add(frame)
        out.append(frame)
    return out


def ingest_file(
    session: Session,
    path: str | Path,
    media_type: str | None = None,
    frames_dir: str | Path | None = None,
    ffprobe: str | None = None,
) -> IngestResult:
    """Ingest one file.  Idempotent on content: same bytes → one asset row."""
    p = Path(path).resolve()
    if not p.is_file():
        return IngestResult(status="error", detail=f"not a file: {p}")
    try:
        sha256, size = hash_file_with_size(p)
    except OSError as exc:
        return IngestResult(status="error", detail=str(exc))

    existing = session.execute(select(Asset).where(Asset.sha256 == sha256)).scalar_one_or_none()
    if existing is not None:
        return IngestResult(
            status="duplicate",
            asset_id=existing.id,
            sha256=sha256,
            media_type=existing.media_type,
        )

    kind = media_type or media_type_for(p)
    stat = p.stat()
    try:
        info = probe_media(
            p,
            media_type=kind,
            ffprobe=ffprobe if ffprobe is not None else get_settings().ffprobe_path,
        )
    except UnidentifiedImageError as exc:
        return IngestResult(status="error", sha256=sha256, detail=f"unreadable: {exc}")
    except Exception as exc:  # pragma: no cover - unexpected decoder explosion
        return IngestResult(status="error", sha256=sha256, detail=str(exc))

    asset = _insert_asset(session, p, sha256, size, stat.st_mtime_ns, info)
    if kind == "image":
        _image_frame(session, asset, p, sha256)
        frames = 1
    else:
        frames_path = Path(frames_dir) if frames_dir else get_settings().data_dir / "frames"
        frames_path.mkdir(parents=True, exist_ok=True)
        rows = _video_frames(session, asset, p, info, frames_path)
        frames = len(rows)

    session.flush()
    return IngestResult(
        status="inserted",
        asset_id=asset.id,
        sha256=sha256,
        frames=frames,
        media_type=kind,
        probe_status=info.probe_status,
        detail=info.probe_detail,
    )


@dataclass(slots=True)
class DirectoryIngestReport:
    scanned: int = 0
    inserted: int = 0
    duplicates: int = 0
    errors: int = 0
    frames: int = 0
    probe_unavailable: int = 0
    watermark_before: int = 0
    watermark_after: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "inserted": self.inserted,
            "duplicates": self.duplicates,
            "errors": self.errors,
            "frames": self.frames,
            "probe_unavailable": self.probe_unavailable,
            "watermark_before": self.watermark_before,
            "watermark_after": self.watermark_after,
        }


def ingest_directory(
    session: Session,
    root: str | Path,
    since_mtime_ns: int | None = None,
    max_files: int | None = None,
) -> DirectoryIngestReport:
    """Incremental ingest of a directory tree into the catalog."""
    watermark = db_watermark(session) if since_mtime_ns is None else int(since_mtime_ns)
    scan = scan_directory(root, since_mtime_ns=watermark, max_files=max_files)
    report = DirectoryIngestReport(
        scanned=scan.new_count,
        watermark_before=scan.watermark_before,
        watermark_after=scan.watermark_after,
    )
    for item in scan.files:
        result = ingest_file(session, item.path)
        if result.status == "inserted":
            report.inserted += 1
            report.frames += result.frames
            if result.probe_status not in (None, "ok"):
                report.probe_unavailable += 1
        elif result.status == "duplicate":
            report.duplicates += 1
        else:
            report.errors += 1
        if len(report.details) < 20:
            report.details.append(
                {
                    "path": item.rel_path,
                    "status": result.status,
                    "frames": result.frames,
                    "detail": result.detail,
                }
            )
    session.flush()
    return report
