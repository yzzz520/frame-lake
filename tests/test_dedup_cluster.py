"""Union-find clustering over perceptual hashes."""

from __future__ import annotations

from pathlib import Path

from framelake.dedup.cluster import UnionFind, cluster_hashes, run_dedup
from framelake.dedup.phash import hamming


def test_union_find_transitivity() -> None:
    uf = UnionFind(5)
    assert uf.components == 5
    assert uf.union(0, 1) is True
    assert uf.union(1, 2) is True
    assert uf.union(0, 2) is False  # already connected
    assert uf.find(0) == uf.find(2)
    assert uf.components == 3
    assert uf.groups()[uf.find(0)] == [0, 1, 2]


def test_cluster_hashes_groups_near_duplicates() -> None:
    base = "1f2e3d4c5b6a7980"
    near = f"{int(base, 16) ^ 0b1111:016x}"  # distance 4
    far = "0000000000000000"
    result = cluster_hashes([base, near, far], threshold=6)

    assert result.n_items == 3
    assert result.n_groups == 2
    assert result.group_of[0] == result.group_of[1]
    assert result.group_of[2] != result.group_of[0]
    assert result.duplicate_count == 1
    assert result.representatives[result.group_of[0]] == 0


def test_cluster_threshold_is_respected() -> None:
    a = "0000000000000000"
    b = f"{0b11111111:016x}"  # distance 8
    assert cluster_hashes([a, b], threshold=6).n_groups == 2
    assert cluster_hashes([a, b], threshold=8).n_groups == 1


def test_cluster_transitive_chain() -> None:
    # 0 – 1 – 2 with each hop <= threshold but the ends further apart
    hashes = [
        "0000000000000000",
        f"{0b1111:016x}",
        f"{0b11111111:016x}",
    ]
    assert hamming(hashes[0], hashes[2]) == 8
    result = cluster_hashes(hashes, threshold=4)
    assert result.n_groups == 1
    assert set(result.groups[result.group_of[0]]) == {0, 1, 2}


def test_cluster_empty_input() -> None:
    result = cluster_hashes([], threshold=6)
    assert result.n_groups == 0 and result.n_items == 0


def test_run_dedup_persists_groups(session, tmp_path: Path, make_image) -> None:
    from framelake.ingest.scanner import ingest_file
    from framelake.synth import _perturb
    import numpy as np
    from PIL import Image

    base_path = make_image(tmp_path, "base.png", color=(70, 110, 150), noise=45.0)
    ingest_file(session, base_path)
    with Image.open(base_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    rng = np.random.default_rng(5)
    for idx in range(2):
        variant = _perturb(arr, rng)
        variant_path = tmp_path / f"variant{idx}.png"
        variant.save(variant_path)
        ingest_file(session, variant_path)
    ingest_file(session, make_image(tmp_path, "other.png", seed=9, color=(200, 60, 60), noise=45.0))

    result = run_dedup(session, threshold=8)
    assert result.n_items == 4
    assert result.n_groups <= 3

    from sqlalchemy import select

    from framelake.db.models import Frame

    frames = list(session.execute(select(Frame).order_by(Frame.id)).scalars())
    assert all(frame.phash and len(frame.phash) == 16 for frame in frames)
    assert all(frame.group_id for frame in frames)
    reps = [frame for frame in frames if frame.is_group_rep]
    assert len(reps) == result.n_groups
    # the perturbed siblings must share a group with the base frame
    assert frames[0].group_id == frames[1].group_id
