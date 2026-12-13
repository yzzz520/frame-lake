"""Pure-numpy quality scorers.

No OpenCV, no SciPy: the Laplacian is a hand-rolled 3x3 convolution and the
exposure metrics are a 256-bin histogram.  Every scorer returns both a
normalised score in ``[0, 1]`` and the raw measurements that produced it, so a
rejected sample can always be explained by a machine-readable reason string
instead of a bare number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from framelake.config import Settings, get_settings
from framelake.ingest.media import load_image_gray

# The classic 4-neighbour Laplacian: [[0,1,0],[1,-4,1],[0,1,0]].
LAPLACIAN_3X3 = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])

# Score weights.  Kept as module constants so tests and docs can quote them.
W_SHARPNESS = 0.45
W_EXPOSURE = 0.35
W_STRUCTURE = 0.20

BLUR_FLOOR = 18.0
CLIP_HI_MAX = 0.22
CLIP_LO_MAX = 0.45
MEAN_DEV_MAX = 0.34
DEAD_FRAME_RATIO = 0.985


def convolve3x3(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Valid-region 3x3 convolution implemented with nine array shifts.

    ``image`` must be 2-D.  Output shape is ``(H-2, W-2)``; the border is not
    padded because quality statistics do not need it and zero-padding would bias
    the variance downwards on small frames.
    """
    if kernel.shape != (3, 3):
        raise ValueError("kernel must be 3x3")
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("image must be 2-D")
    h, w = arr.shape
    if h < 3 or w < 3:
        raise ValueError("image is smaller than the 3x3 kernel")
    out = np.zeros((h - 2, w - 2), dtype=np.float64)
    for ky in range(3):
        for kx in range(3):
            weight = float(kernel[ky, kx])
            if weight == 0.0:
                continue
            out += weight * arr[ky : ky + h - 2, kx : kx + w - 2]
    return out


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian response — the standard focus measure.

    Sharp frames produce large second-derivative responses; a blurred or
    up-scaled frame flattens them, so the variance collapses toward zero.
    """
    response = convolve3x3(gray, LAPLACIAN_3X3)
    return float(response.var())


def exposure_stats(gray: np.ndarray) -> dict[str, float]:
    """Histogram-based exposure measurements (all ratios in ``[0, 1]``)."""
    arr = np.asarray(gray, dtype=np.float64)
    total = arr.size
    if total == 0:
        raise ValueError("empty image")
    counts, _edges = np.histogram(arr, bins=256, range=(0.0, 256.0))
    clip_hi = float(counts[250:].sum() / total)  # pixels at/over 250
    clip_lo = float(counts[:6].sum() / total)  # pixels at/under 5
    mean = float(arr.mean())
    return {
        "clip_hi_ratio": clip_hi,
        "clip_lo_ratio": clip_lo,
        "mean": mean,
        "std": float(arr.std()),
        "mean_dev": abs(mean - 127.5) / 127.5,
        "median": float(np.median(arr)),
    }


def dead_frame_ratio(gray: np.ndarray, low: float = 8.0, high: float = 247.0) -> dict[str, float]:
    """Fraction of pixels pinned to black / white — catches sensor-dead frames."""
    arr = np.asarray(gray, dtype=np.float64)
    total = arr.size
    if total == 0:
        raise ValueError("empty image")
    return {
        "black_ratio": float((arr <= low).mean()),
        "white_ratio": float((arr >= high).mean()),
    }


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, value)))


@dataclass(slots=True)
class QualityScore:
    score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    hard_fail: bool = False

    @property
    def sharpness_score(self) -> float:
        return float(self.metrics.get("sharpness_score", 0.0))

    @property
    def exposure_score(self) -> float:
        return float(self.metrics.get("exposure_score", 0.0))

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "reasons": list(self.reasons),
            "metrics": self.metrics,
            "hard_fail": self.hard_fail,
        }


def score_frame(
    gray: np.ndarray,
    settings: Settings | None = None,
    width: int | None = None,
    height: int | None = None,
) -> QualityScore:
    """Score one decoded grayscale frame.

    ``width``/``height`` default to the array shape; pass them explicitly when the
    array was resized before scoring.
    """
    cfg = settings or get_settings()
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("score_frame expects a 2-D grayscale array")
    h, w = arr.shape
    width = int(width or w)
    height = int(height or h)

    reasons: list[str] = []
    metrics: dict[str, Any] = {}
    hard_fail = False

    if h < 8 or w < 8:
        raise ValueError("frame smaller than 8x8 cannot be scored")

    # --- sharpness ---------------------------------------------------------
    lap_var = laplacian_variance(arr)
    # saturating ratio: matches the floor at 0.5, approaches 1 for crisp frames
    sharpness = _clamp(lap_var / (lap_var + cfg.blur_var_floor))
    metrics["laplacian_var"] = round(lap_var, 4)
    metrics["sharpness_score"] = round(sharpness, 4)
    if lap_var < cfg.blur_var_floor:
        reasons.append(f"blurry:laplacian_var={lap_var:.2f}<{cfg.blur_var_floor:.1f}")

    # --- exposure ----------------------------------------------------------
    expo = exposure_stats(arr)
    metrics.update({k: round(v, 4) for k, v in expo.items()})
    clip_penalty = max(
        expo["clip_hi_ratio"] / cfg.clip_hi_ratio_max,
        expo["clip_lo_ratio"] / cfg.clip_lo_ratio_max,
    )
    mean_penalty = expo["mean_dev"] / cfg.mean_dev_max
    exposure_score = _clamp(1.0 - max(clip_penalty, mean_penalty))
    metrics["exposure_score"] = round(exposure_score, 4)
    if expo["clip_hi_ratio"] > cfg.clip_hi_ratio_max:
        reasons.append(
            f"overexposed:clip_hi_ratio={expo['clip_hi_ratio']:.3f}>{cfg.clip_hi_ratio_max:.2f}"
        )
    if expo["clip_lo_ratio"] > cfg.clip_lo_ratio_max:
        reasons.append(
            f"underexposed:clip_lo_ratio={expo['clip_lo_ratio']:.3f}>{cfg.clip_lo_ratio_max:.2f}"
        )
    if expo["mean_dev"] > cfg.mean_dev_max:
        reasons.append(
            f"exposure_bias:mean_dev={expo['mean_dev']:.3f}>{cfg.mean_dev_max:.2f}"
        )

    # --- dead frames -------------------------------------------------------
    dead = dead_frame_ratio(arr)
    metrics.update({k: round(v, 4) for k, v in dead.items()})
    if dead["black_ratio"] >= cfg.dead_frame_ratio:
        reasons.append(f"all_black:black_ratio={dead['black_ratio']:.3f}")
        hard_fail = True
    if dead["white_ratio"] >= cfg.dead_frame_ratio:
        reasons.append(f"all_white:white_ratio={dead['white_ratio']:.3f}")
        hard_fail = True

    # --- geometry ----------------------------------------------------------
    min_side = min(width, height)
    res_ratio = _clamp(min_side / cfg.min_side_px)
    aspect = (width / height) if height else 0.0
    metrics["min_side"] = min_side
    metrics["aspect_ratio"] = round(aspect, 4)
    aspect_ok = cfg.min_aspect <= aspect <= cfg.max_aspect
    if min_side < cfg.min_side_px:
        reasons.append(f"low_resolution:min_side={min_side}<{cfg.min_side_px}")
        hard_fail = True
    if not aspect_ok:
        reasons.append(
            f"aspect_abnormal:aspect={aspect:.2f} not in [{cfg.min_aspect},{cfg.max_aspect}]"
        )
        hard_fail = True
    structure = _clamp(res_ratio * (1.0 if aspect_ok else 0.0))
    metrics["structure_score"] = round(structure, 4)

    score = _clamp(
        W_SHARPNESS * sharpness + W_EXPOSURE * exposure_score + W_STRUCTURE * structure
    )
    if hard_fail:
        # Hard failures must not be able to hide behind a good numeric score.
        score = min(score, cfg.quality_pass_score - 0.01)
    return QualityScore(
        score=round(score, 4), reasons=reasons, metrics=metrics, hard_fail=hard_fail
    )


def score_path(path: str | Path, settings: Settings | None = None) -> QualityScore:
    """Decode a file and score it.  Raises ``UnidentifiedImageError`` for junk."""
    gray = load_image_gray(path)
    return score_frame(gray, settings=settings)
