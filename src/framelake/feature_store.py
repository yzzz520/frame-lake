"""Feature definitions shared by the Spark jobs and the Python API.

Kept out of the jobs so the arithmetic is testable without a JVM: every function
here is pure (a path or a scalar in, plain values out), and the Spark jobs only do
I/O and DataFrame plumbing around them. That split is also what lets the test-suite
assert the feature contract while Spark is unavailable.

Features produced per frame:

======================  =========================================================
column                  definition
======================  =========================================================
``brightness``          mean luminance (0-255) of the decoded frame
``blur_score``          variance of the 3x3 Laplacian response (focus measure)
``sharpness_score``     ``var / (var + blur_var_floor)`` in (0, 1)
``exposure_score``      1 - max(clipping penalty, mean-deviation penalty), in [0, 1]
``aspect_ratio``        width / height
``dimension_bucket``    ``<256`` / ``256-511`` / ``512-1023`` / ``1024-2047`` / ``>=2048``
``nibble_0..15``        count of each hex digit in the 64-bit pHash (16 ints)
======================  =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from framelake.config import get_settings
from framelake.ingest.media import load_image_gray
from framelake.quality.scorers import exposure_stats, laplacian_variance

NIBBLES = 16
NIBBLE_COLUMNS = tuple(f"nibble_{index}" for index in range(NIBBLES))

DIMENSION_BUCKETS: tuple[str, ...] = (
    "<256",
    "256-511",
    "512-1023",
    "1024-2047",
    ">=2048",
)


def dimension_bucket(width: int, height: int) -> str:
    """Bucket by the *short* side — what actually limits usable detail."""
    short_side = min(int(width), int(height))
    if short_side < 256:
        return "<256"
    if short_side < 512:
        return "256-511"
    if short_side < 1024:
        return "512-1023"
    if short_side < 2048:
        return "1024-2047"
    return ">=2048"


def nibble_counts(phash_hex: str) -> list[int]:
    """Count how often each hex digit appears in a 16-character pHash.

    A cheap 16-bin fingerprint of the hash pattern: two frames with a similar
    nibble histogram tend to sit close in Hamming space, so this is usable as a
    pre-aggregation dimension in SQL without a UDF.
    """
    counts = [0] * NIBBLES
    if not phash_hex:
        return counts
    for char in str(phash_hex).lower()[:16]:
        value = int(char, 16) if char in "0123456789abcdef" else -1
        if value >= 0:
            counts[value] += 1
    return counts


@dataclass(slots=True)
class FrameFeatures:
    brightness: float
    blur_score: float
    sharpness_score: float
    exposure_score: float
    aspect_ratio: float
    dimension_bucket: str
    width: int
    height: int
    nibble_counts: list[int] = field(default_factory=lambda: [0] * NIBBLES)
    error: str | None = None

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "brightness": self.brightness,
            "blur_score": self.blur_score,
            "sharpness_score": self.sharpness_score,
            "exposure_score": self.exposure_score,
            "aspect_ratio": self.aspect_ratio,
            "dimension_bucket": self.dimension_bucket,
            "width": self.width,
            "height": self.height,
            "error": self.error,
        }
        for name, value in zip(NIBBLE_COLUMNS, self.nibble_counts):
            row[name] = int(value)
        return row


def compute_frame_features(
    path: str | Path, width: int = 0, height: int = 0, phash: str | None = None
) -> FrameFeatures:
    """Decode one frame and derive its features.

    ``width``/``height`` come from the catalog; when they are missing the decoded
    array's shape is used instead. Decode failures are recorded rather than raised:
    a Spark job over 10^5 frames must not die on one corrupt file.
    """
    cfg = get_settings()
    try:
        gray = load_image_gray(path)
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed silently
        return FrameFeatures(
            brightness=0.0,
            blur_score=0.0,
            sharpness_score=0.0,
            exposure_score=0.0,
            aspect_ratio=0.0,
            dimension_bucket=dimension_bucket(width or 0, height or 0),
            width=int(width or 0),
            height=int(height or 0),
            nibble_counts=nibble_counts(phash or ""),
            error=f"{type(exc).__name__}: {exc}",
        )

    arr = np.asarray(gray, dtype=np.float64)
    h, w = arr.shape[:2]
    use_width = int(width or w)
    use_height = int(height or h)
    lap_var = laplacian_variance(arr)
    stats = exposure_stats(arr)
    sharpness = float(lap_var / (lap_var + cfg.blur_var_floor)) if lap_var >= 0 else 0.0
    clip_penalty = max(
        stats["clip_hi_ratio"] / max(cfg.clip_hi_ratio_max, 1e-9),
        stats["clip_lo_ratio"] / max(cfg.clip_lo_ratio_max, 1e-9),
    )
    mean_penalty = stats["mean_dev"] / max(cfg.mean_dev_max, 1e-9)
    exposure = float(min(1.0, max(0.0, 1.0 - max(clip_penalty, mean_penalty))))
    return FrameFeatures(
        brightness=float(stats["mean"]),
        blur_score=float(lap_var),
        sharpness_score=sharpness,
        exposure_score=exposure,
        aspect_ratio=float(use_width / use_height) if use_height else 0.0,
        dimension_bucket=dimension_bucket(use_width, use_height),
        width=use_width,
        height=use_height,
        nibble_counts=nibble_counts(phash or ""),
    )


# ---------------------------------------------------------------------------
# Spark contract
# ---------------------------------------------------------------------------
# The output row order *and* the dtypes live here, not in the job, so the RDD map
# and the StructType cannot drift apart. ``kind`` values: "int", "double", "str".
FEATURE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("frame_id", "int"),
    ("split", "str"),
    ("group_id", "str"),
    ("label", "str"),
    ("quality_bucket", "str"),
    ("brightness", "double"),
    ("blur_score", "double"),
    ("sharpness_score", "double"),
    ("exposure_score", "double"),
    ("aspect_ratio", "double"),
    ("dimension_bucket", "str"),
    ("width", "int"),
    ("height", "int"),
    ("error", "str"),
) + tuple((name, "int") for name in NIBBLE_COLUMNS)


def process_index_row(row) -> tuple:
    """Map one frame-index row (a Spark ``Row`` or a dict) to a feature tuple.

    This function must live in an *importable installed module*: Spark serialises
    the closure by reference, so a job module loaded from ``jobs/`` by path would
    fail on the workers with ``ModuleNotFoundError``.
    """
    features = compute_frame_features(
        row["path"] or "",
        width=row["width"] or 0,
        height=row["height"] or 0,
        phash=row["phash"],
    )
    payload = features.as_row()
    values: list[Any] = [
        row["frame_id"],
        row["split"],
        row["group_id"] or "",
        row["label"] or "unknown",
        row["quality_bucket"] or "B",
    ]
    values.extend(
        [
            payload["brightness"],
            payload["blur_score"],
            payload["sharpness_score"],
            payload["exposure_score"],
            payload["aspect_ratio"],
            payload["dimension_bucket"],
            payload["width"],
            payload["height"],
            payload["error"],
        ]
    )
    values.extend(payload[name] for name in NIBBLE_COLUMNS)
    return tuple(values)
