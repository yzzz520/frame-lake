"""Media probing: Pillow for images, ffprobe/ffmpeg for video.

Video support is optional by design.  When ``ffprobe`` is not installed (CI,
containers without ffmpeg, a locked-down laptop) ``probe_video`` returns a
``MediaInfo`` with ``probe_status="unavailable"`` instead of raising, and the
ingest path stores that verdict.  Downstream code can therefore always assume a
row exists and simply skip frame extraction.
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

_EXIF_MODEL = 272
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_DATETIME = 306

# ffprobe statuses that mean "this file is fine, our tooling is not".
_UNPROBED = {
    "ok": "probe succeeded",
    "unavailable": "ffprobe binary not available",
    "error": "ffprobe failed",
}


@dataclass(slots=True)
class MediaInfo:
    media_type: str
    width: int = 0
    height: int = 0
    duration_ms: int = 0
    fps: float | None = None
    bitrate: int | None = None
    color_space: str | None = None
    device_model: str | None = None
    shot_at: _dt.datetime | None = None
    frames: int | None = None
    probe_status: str = "ok"
    probe_detail: str | None = None
    exif: dict[str, Any] = field(default_factory=dict)

    @property
    def aspect_ratio(self) -> float:
        if self.height <= 0:
            return 0.0
        return self.width / self.height

    @property
    def pixels(self) -> int:
        return max(0, self.width) * max(0, self.height)


def media_type_for(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return "image"


def _parse_exif_datetime(value: Any) -> _dt.datetime | None:
    if not value:
        return None
    text = str(value).strip().split(".")[0]
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            return _dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _fraction_to_float(value: str | None) -> float | None:
    if not value:
        return None
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            n, d = float(num), float(den)
        except ValueError:
            return None
        return n / d if d else None
    try:
        return float(value)
    except ValueError:
        return None


def probe_image(path: str | Path) -> MediaInfo:
    """Read dimensions/mode/EXIF with Pillow.  Raises ``UnidentifiedImageError``
    only for bytes that are not an image at all."""
    p = Path(path)
    try:
        with Image.open(p) as img:
            width, height = img.size
            info = MediaInfo(
                media_type="image",
                width=int(width),
                height=int(height),
                color_space=img.mode,
                frames=getattr(img, "n_frames", 1),
            )
            exif: dict[str, Any] = {}
            try:
                raw = img.getexif()
            except Exception as exc:  # pragma: no cover - corrupt EXIF block
                raw = None
                info.probe_detail = f"exif unreadable: {exc}"
            if raw:
                for tag, key in (
                    (_EXIF_MODEL, "Model"),
                    (_EXIF_DATETIME_ORIGINAL, "DateTimeOriginal"),
                    (_EXIF_DATETIME, "DateTime"),
                ):
                    try:
                        value = raw.get(tag)
                    except Exception:  # pragma: no cover - defensive
                        value = None
                    if value:
                        exif[key] = str(value)
                if "Model" in exif:
                    info.device_model = exif["Model"][:128]
                shot = _parse_exif_datetime(
                    exif.get("DateTimeOriginal") or exif.get("DateTime")
                )
                info.shot_at = shot
            info.exif = exif
            if p.suffix.lower() in {".gif", ".tif", ".tiff"}:
                info.frames = getattr(img, "n_frames", 1)
            return info
    except UnidentifiedImageError:
        raise
    except OSError as exc:
        raise UnidentifiedImageError(f"{p}: {exc}") from exc


def _ffprobe_binary(candidate: str | None) -> str | None:
    if not candidate:
        return None
    found = shutil.which(candidate)
    if found:
        return found
    p = Path(candidate)
    if p.exists() and p.is_file():
        return str(p)
    return None


def probe_video(
    path: str | Path,
    ffprobe: str | None = None,
    timeout_s: float = 20.0,
) -> MediaInfo:
    """Probe a video with ffprobe, degrading to ``probe_status='unavailable'``."""
    p = Path(path)
    binary = _ffprobe_binary(ffprobe)
    if binary is None:
        return MediaInfo(
            media_type="video",
            probe_status="unavailable",
            probe_detail=f"ffprobe not found (looked for {ffprobe!r})",
        )
    cmd = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return MediaInfo(
            media_type="video", probe_status="error", probe_detail=str(exc)
        )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        return MediaInfo(
            media_type="video",
            probe_status="error",
            probe_detail=detail[-1] if detail else f"ffprobe exit {proc.returncode}",
        )
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return MediaInfo(
            media_type="video", probe_status="error", probe_detail=f"bad json: {exc}"
        )

    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

    duration = fmt.get("duration") or video_stream.get("duration") or 0
    try:
        duration_ms = int(float(duration) * 1000)
    except (TypeError, ValueError):
        duration_ms = 0
    try:
        bitrate = int(float(fmt.get("bit_rate"))) if fmt.get("bit_rate") else None
    except (TypeError, ValueError):
        bitrate = None

    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
    device = (
        tags.get("com.apple.quicktime.model")
        or tags.get("model")
        or tags.get("handler_name")
        or video_stream.get("tags", {}).get("handler_name")
    )
    shot_at = _parse_exif_datetime(
        tags.get("creation_time") or video_stream.get("tags", {}).get("creation_time")
    )

    return MediaInfo(
        media_type="video",
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        duration_ms=duration_ms,
        fps=_fraction_to_float(video_stream.get("avg_frame_rate")),
        bitrate=bitrate,
        color_space=video_stream.get("pix_fmt"),
        device_model=str(device)[:128] if device else None,
        shot_at=shot_at,
        frames=int(audio_stream.get("nb_frames") or 0) or None,
        probe_status="ok",
        probe_detail=f"codec={video_stream.get('codec_name')}",
        exif={"format_name": fmt.get("format_name"), "tags": tags},
    )


def probe_media(
    path: str | Path,
    media_type: str | None = None,
    ffprobe: str | None = None,
    timeout_s: float = 20.0,
) -> MediaInfo:
    kind = media_type or media_type_for(path)
    if kind == "video":
        return probe_video(path, ffprobe=ffprobe, timeout_s=timeout_s)
    return probe_image(path)


# ---------------------------------------------------------------------------
# decoding helpers (numpy arrays, no OpenCV)
# ---------------------------------------------------------------------------
def load_image_rgb(path: str | Path) -> np.ndarray:
    """Decode to ``uint8`` HxWx3 RGB."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def load_image_gray(path: str | Path) -> np.ndarray:
    """Decode to ``float32`` HxW luminance in ``[0, 255]``."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32).copy()


def extract_video_frames(
    path: str | Path,
    out_dir: str | Path,
    count: int = 8,
    ffmpeg: str | None = None,
    duration_ms: int | None = None,
    timeout_s: float = 60.0,
) -> list[Path]:
    """Extract ``count`` evenly spaced JPEG frames with ffmpeg.

    Returns the written paths.  An empty list means ffmpeg is unavailable or the
    extraction failed; callers record that fact rather than crashing ingest.
    """
    binary = _ffprobe_binary(ffmpeg or "ffmpeg")
    if binary is None or count <= 0:
        return []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    span = max(1, duration_ms or 1000)
    for idx in range(count):
        ts_s = (span / 1000.0) * (idx + 0.5) / count
        target = out / f"frame_{idx:04d}.jpg"
        cmd = [
            binary,
            "-v",
            "error",
            "-y",
            "-ss",
            f"{ts_s:.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(target),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0 and target.exists() and target.stat().st_size > 0:
            written.append(target)
    return written
