"""64-dim DCT descriptor and the fused dedup rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from framelake.dedup.cluster import cluster_items, run_dedup
from framelake.dedup.descriptor import (
    DESCRIPTOR_DIM,
    cosine,
    cosine_matrix,
    descriptor_from_gray,
    descriptor_from_list,
    descriptor_from_path,
    descriptor_to_list,
)
from framelake.dedup.phash import phash_from_path
from framelake.synth import generate


def test_descriptor_shape_and_unit_norm(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "a.png", color=(70, 110, 150), noise=40.0)
    vec = descriptor_from_path(path)
    assert vec.shape == (DESCRIPTOR_DIM,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-9)


def test_dc_is_removed_so_brightness_shift_barely_moves_it(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "base.png", color=(70, 110, 150), noise=40.0)
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.int16)
        brighter = np.clip(arr + 40, 0, 255).astype(np.uint8)
    base = descriptor_from_gray(np.asarray(Image.open(path).convert("L"), dtype=np.float32))
    shifted = descriptor_from_gray(
        np.asarray(Image.fromarray(brighter).convert("L"), dtype=np.float32)
    )
    # with DC kept, a +40 brightness shift drops cosine far below the threshold
    assert cosine(base, shifted) > 0.99


def test_cosine_bounds_and_list_roundtrip(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "a.png", color=(20, 200, 120), noise=30.0)
    vec = descriptor_from_path(path)
    assert cosine(vec, vec) == pytest.approx(1.0, abs=1e-9)
    restored = descriptor_from_list(descriptor_to_list(vec))
    assert cosine(vec, restored) > 0.999
    with pytest.raises(ValueError):
        descriptor_from_list([0.5, 0.5])


def test_cosine_matrix_matches_pairwise(make_image, tmp_path: Path) -> None:
    vectors = [
        descriptor_from_path(make_image(tmp_path, f"m{i}.png", seed=i, color=(30 * i, 120, 90), noise=35.0))
        for i in range(4)
    ]
    matrix = cosine_matrix(vectors)
    assert matrix.shape == (4, 4)
    for i in range(4):
        assert matrix[i][i] == pytest.approx(1.0)
        for j in range(4):
            assert matrix[i][j] == pytest.approx(cosine(vectors[i], vectors[j]))


def test_fused_clustering_recovers_what_the_hash_misses(tmp_path: Path) -> None:
    """Real data: the descriptor closes the gap the pHash threshold leaves open."""
    report = generate(n=60, out_dir=tmp_path / "corpus", seed=21, dup_ratio=0.3, defect_ratio=0.0)
    truth: dict[str, str] = {}
    for cluster_id, members in report.clusters.items():
        for index in members:
            truth[report.records[index].path] = cluster_id

    paths = sorted(truth)
    hashes = [phash_from_path(p) for p in paths]
    descriptors = [descriptor_to_list(descriptor_from_path(p)) for p in paths]

    hash_only = cluster_items(hashes, threshold=8, descriptors=None)
    fused = cluster_items(hashes, threshold=8, descriptors=descriptors, cosine_threshold=0.995)

    def pair_recall(result) -> float:
        hits = total = 0
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                if truth[paths[i]] and truth[paths[i]] == truth[paths[j]]:
                    total += 1
                    if result.group_of[i] == result.group_of[j]:
                        hits += 1
        return hits / total if total else 0.0

    def cluster_recall(result) -> float:
        recovered = total = 0
        for cluster_id in set(truth.values()):
            members = [index for index, p in enumerate(paths) if truth[p] == cluster_id]
            total += 1
            if len({result.group_of[index] for index in members}) == 1:
                recovered += 1
        return recovered / total if total else 0.0

    assert pair_recall(fused) >= pair_recall(hash_only)
    assert cluster_recall(fused) >= cluster_recall(hash_only)
    assert pair_recall(fused) == pytest.approx(1.0)
    # the fusion must not collapse unrelated frames: groups stay close in count
    assert fused.n_groups >= hash_only.n_groups - 5


def test_cluster_items_requires_aligned_descriptors() -> None:
    with pytest.raises(ValueError):
        cluster_items(["0" * 16, "1" * 16], descriptors=[[0.0] * DESCRIPTOR_DIM])


def test_run_dedup_persists_descriptor(session, make_image, tmp_path: Path) -> None:
    from framelake.ingest.scanner import ingest_file

    ingest_file(session, make_image(tmp_path, "base.png", color=(70, 110, 150), noise=45.0))
    run_dedup(session)

    from sqlalchemy import select

    from framelake.db.models import Frame

    frame = session.execute(select(Frame)).scalars().first()
    assert frame is not None
    assert frame.descriptor is not None and len(frame.descriptor) == DESCRIPTOR_DIM
    assert frame.group_id
