"""Perceptual hash: DCT correctness, stability, distance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from framelake.dedup.phash import (
    HASH_SIZE,
    dct2,
    dct_matrix,
    hamming,
    hamming_matrix,
    phash_from_gray,
    phash_from_path,
)


def test_dct_matrix_is_orthonormal() -> None:
    for n in (4, 8, 32):
        matrix = dct_matrix(n)
        identity = matrix @ matrix.T
        assert np.allclose(identity, np.eye(n), atol=1e-10)


def test_dct2_matches_direct_formula() -> None:
    rng = np.random.default_rng(1)
    block = rng.normal(size=(8, 8))
    matrix = dct_matrix(8)
    expected = matrix @ block @ matrix.T
    assert np.allclose(dct2(block), expected)


def test_dct2_energy_compaction() -> None:
    """A smooth ramp has almost all energy in the low-frequency corner."""
    ramp = np.tile(np.linspace(0, 255, 32), (32, 1))
    coeffs = np.abs(dct2(ramp))
    low = coeffs[:HASH_SIZE, :HASH_SIZE].sum()
    total = coeffs.sum()
    assert low / total > 0.85
    assert np.unravel_index(np.argmax(coeffs), coeffs.shape) == (0, 0)


def test_phash_is_16_hex_chars() -> None:
    rng = np.random.default_rng(2)
    digest = phash_from_gray(rng.random((64, 64)) * 255)
    assert len(digest) == 16
    int(digest, 16)  # raises if not hex


def test_identical_images_hash_identically(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "same.png", color=(60, 90, 120), noise=35.0)
    assert phash_from_path(path) == phash_from_path(path)


def test_brightness_shift_keeps_distance_small(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "base.png", color=(60, 90, 120), noise=35.0)
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.int16)
        brighter = Image.fromarray(np.clip(arr + 12, 0, 255).astype(np.uint8))
        dimmer = Image.fromarray(np.clip(arr - 12, 0, 255).astype(np.uint8))
    base_hash = phash_from_path(path)
    assert hamming(base_hash, phash_from_gray(np.asarray(brighter.convert("L"), dtype=np.float32))) <= 6
    assert hamming(base_hash, phash_from_gray(np.asarray(dimmer.convert("L"), dtype=np.float32))) <= 6


def test_unrelated_textures_are_far_apart(make_image, tmp_path: Path) -> None:
    a = phash_from_path(make_image(tmp_path, "a.png", seed=1, color=(40, 60, 200), noise=50.0))
    b = phash_from_path(make_image(tmp_path, "b.png", seed=2, color=(200, 90, 40), noise=50.0))
    assert hamming(a, b) > 10


def test_hamming_matrix_matches_pairwise(make_image, tmp_path: Path) -> None:
    hashes = [
        phash_from_path(make_image(tmp_path, f"m{i}.png", seed=i, color=(30 * i % 255, 90, 120), noise=40.0))
        for i in range(4)
    ]
    matrix = hamming_matrix(hashes)
    assert matrix.shape == (4, 4)
    for i in range(4):
        assert matrix[i][i] == 0
        for j in range(4):
            assert matrix[i][j] == hamming(hashes[i], hashes[j])
            assert matrix[i][j] == matrix[j][i]


def test_hamming_matrix_empty() -> None:
    assert hamming_matrix([]).shape == (0, 0)
