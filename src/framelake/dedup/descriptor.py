"""64-dimension low-frequency DCT descriptor — the second dedup signal.

Why a second signal at all: the 64-bit perceptual hash is a *decision* (one bit per
low-frequency coefficient, thresholded at the median). Two frames of the same burst
can land on opposite sides of that threshold in a handful of coefficients, and the
Hamming distance then crosses the merge threshold even though the two frames look
identical. The descriptor keeps the *magnitude* of the same 64 coefficients, so two
frames that are visually the same land almost on top of each other in cosine
distance even when their hashed bits disagree.

It is deliberately **not** a learned embedding:

* same 32x32 grayscale block, same 2-D DCT-II, same 8x8 low-frequency corner as the
  hash — one decode, two cheap signals, no second model pass;
* the DC (mean-luminance) coefficient is dropped, so the vector describes structure
  rather than exposure;
* L2-normalised, so cosine similarity is a dot product;
* 64 float values per frame, JSON-serialisable, no ANN index required;
* deterministic and offline: the test-suite computes it without downloading weights.

The fusion rule lives in :func:`framelake.dedup.cluster.cluster_items`: two frames
are in the same group when ``hamming <= 8`` **or** ``cosine >= 0.995``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from framelake.dedup.phash import HASH_SIZE, dct2, to_32x32

DESCRIPTOR_DIM = HASH_SIZE * HASH_SIZE  # 64
# Chosen from scripts/hash_calibration.py on 480 frames / 216 duplicate pairs:
# 0.995 merges 216/216 duplicate pairs (100%) with 35 false merges (0.031%),
# dominating 0.99 (same recall, 119 false merges). See docs/benchmark.md §10.
DEFAULT_COSINE_THRESHOLD = 0.995
_EPS = 1e-12


def descriptor_from_gray(gray: np.ndarray) -> np.ndarray:
    """32x32 grayscale -> L2-normalised 64-vector of low-frequency DCT coefficients.

    The DC coefficient is zeroed before normalising. DC *is* the mean luminance and
    it dominates the vector by two orders of magnitude, so keeping it makes every
    pair of frames look identical under cosine (measured during development:
    intra-cluster cosine 1.000 and *unrelated* cosine up to 0.9999 — the signal is
    destroyed). Dropping DC leaves the 63 structural coefficients, which is what
    "same scene" actually means; mean brightness is already a separate feature.
    """
    block = to_32x32(gray)
    coeffs = dct2(block)[:HASH_SIZE, :HASH_SIZE].reshape(-1).copy()
    coeffs[0] = 0.0
    norm = float(np.linalg.norm(coeffs))
    if norm < _EPS:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float64)
    return coeffs / norm


def descriptor_from_image(image: Image.Image) -> np.ndarray:
    return descriptor_from_gray(np.asarray(image.convert("L"), dtype=np.float32))


def descriptor_from_path(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return descriptor_from_image(image)


def descriptor_to_list(vec: np.ndarray) -> list[float]:
    """Round for stable JSON storage (6 decimals is far below any threshold)."""
    return [round(float(value), 6) for value in np.asarray(vec, dtype=np.float64)]


def descriptor_from_list(values: Sequence[float]) -> np.ndarray:
    vec = np.asarray(list(values), dtype=np.float64)
    if vec.size != DESCRIPTOR_DIM:
        raise ValueError(f"descriptor must have {DESCRIPTOR_DIM} values, got {vec.size}")
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > _EPS else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two descriptors (normalisation is not required)."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size != vb.size:
        raise ValueError("descriptor sizes differ")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < _EPS:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def cosine_matrix(descriptors: Sequence[np.ndarray]) -> np.ndarray:
    """``n x n`` cosine similarity matrix (rows are descriptor vectors)."""
    if not descriptors:
        return np.zeros((0, 0), dtype=np.float64)
    matrix = np.vstack(
        [np.asarray(d, dtype=np.float64).reshape(1, -1) for d in descriptors]
    )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms < _EPS] = 1.0
    unit = matrix / norms
    return np.clip(unit @ unit.T, -1.0, 1.0)
