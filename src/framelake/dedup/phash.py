"""64-bit perceptual hash, implemented from scratch on numpy.

Pipeline (Krawetz-style, no OpenCV):

1. decode → grayscale → resize to ``32x32`` (``8 * highfreq_factor``);
2. 2-D DCT-II over that block (hand-written orthonormal matrix product);
3. keep the top-left ``8x8`` low-frequency coefficients;
4. compare each coefficient against the median of those 64 → 1 bit each;
5. pack the 64 bits into one integer, rendered as 16 hex characters.

Two frames of the same scene survive JPEG re-encoding, mild brightness/contrast
shifts and small rotations with a Hamming distance of a few bits; unrelated
scenes land near 32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

HASH_SIZE = 8
HIGHRF_FACTOR = 4
IMAGE_SIZE = HASH_SIZE * HIGHRF_FACTOR  # 32


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix: ``DCT(x) = C @ x @ C.T``."""
    if n <= 0:
        raise ValueError("n must be positive")
    k = np.arange(n, dtype=np.float64).reshape(-1, 1)
    samples = np.arange(n, dtype=np.float64).reshape(1, -1)
    matrix = np.cos(np.pi * (2.0 * samples + 1.0) * k / (2.0 * n))
    matrix[0, :] *= np.sqrt(1.0 / n)
    matrix[1:, :] *= np.sqrt(2.0 / n)
    return matrix


_DCT_CACHE: dict[int, np.ndarray] = {}


def _dct(n: int) -> np.ndarray:
    matrix = _DCT_CACHE.get(n)
    if matrix is None:
        matrix = dct_matrix(n)
        _DCT_CACHE[n] = matrix
    return matrix


def dct2(block: np.ndarray) -> np.ndarray:
    """Separable 2-D DCT-II over a square float block."""
    arr = np.asarray(block, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("dct2 expects a square 2-D array")
    matrix = _dct(arr.shape[0])
    return matrix @ arr @ matrix.T


def to_32x32(gray: np.ndarray) -> np.ndarray:
    """Grayscale → 32×32 float block, shared by the hash and the descriptor."""
    arr = np.asarray(gray, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("gray image must be 2-D")
    if arr.shape == (IMAGE_SIZE, IMAGE_SIZE):
        return arr.astype(np.float64)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float64)


_to_32x32 = to_32x32  # backwards-compatible alias used inside this module


def phash_from_gray(gray: np.ndarray) -> str:
    """Hash a 2-D grayscale array; returns 16 lowercase hex characters."""
    block = _to_32x32(gray)
    coeffs = dct2(block)[:HASH_SIZE, :HASH_SIZE]
    median = float(np.median(coeffs))
    bits = (coeffs > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def phash_from_image(image: Image.Image) -> str:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return phash_from_gray(gray)


def phash_from_path(path: str | Path) -> str:
    with Image.open(path) as image:
        return phash_from_image(image)


def hamming(a_hex: str, b_hex: str) -> int:
    """Bit distance between two 16-hex-char hashes."""
    return (int(a_hex, 16) ^ int(b_hex, 16)).bit_count()


def hamming_matrix(hashes: list[str]) -> np.ndarray:
    """Full ``n x n`` Hamming distance matrix.

    Vectorised by XOR-ing 64-bit values and popcounting the bytes with
    ``np.unpackbits`` — works on every numpy 1.x/2.x without ``bit_count``.
    """
    if not hashes:
        return np.zeros((0, 0), dtype=np.uint8)
    values = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    xor = np.bitwise_xor(values[:, None], values[None, :])
    bits = np.unpackbits(xor.view(np.uint8).reshape(*xor.shape, 8), axis=2)
    return bits.sum(axis=2).astype(np.uint8)
