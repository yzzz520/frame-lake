"""Synthetic generator: determinism, defects, and near-duplicate clusters."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from framelake.dedup.phash import hamming, phash_from_path
from framelake.synth import CLASS_PROFILES, DEFECTS, generate, load_records, render_base


def _digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_generation_is_deterministic_for_a_seed(tmp_path: Path) -> None:
    first = generate(n=12, out_dir=tmp_path / "a", seed=99)
    second = generate(n=12, out_dir=tmp_path / "b", seed=99)
    assert [_digest(r.path) for r in first.records] == [_digest(r.path) for r in second.records]
    other = generate(n=12, out_dir=tmp_path / "c", seed=100)
    assert _digest(other.records[0].path) != _digest(first.records[0].path)


def test_manifest_is_written_and_reloadable(tmp_path: Path) -> None:
    report = generate(n=10, out_dir=tmp_path / "out", seed=3)
    manifest = Path(report.out_dir) / "synth_manifest.json"
    assert manifest.exists()
    records = load_records(manifest)
    assert len(records) == report.n
    assert {r.index for r in records} == set(range(report.n))


def test_defects_are_injected(tmp_path: Path) -> None:
    report = generate(n=60, out_dir=tmp_path / "out", seed=5, defect_ratio=0.4)
    assert set(report.defect_counts) <= set(DEFECTS)
    assert sum(report.defect_counts.values()) > 0
    for record in report.records:
        assert Path(record.path).exists()
        with Image.open(record.path) as img:
            assert img.size[0] > 0 and img.size[1] > 0


def test_black_and_overexposed_defects_change_pixels(tmp_path: Path) -> None:
    from framelake.quality.scorers import exposure_stats

    report = generate(
        n=40,
        out_dir=tmp_path / "out",
        seed=11,
        defect_ratio=0.5,
        defect_kinds=("black", "overexposed"),
    )
    kinds = {record.defect for record in report.records if record.defect}
    assert kinds == {"black", "overexposed"}

    for record in report.records:
        with Image.open(record.path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float64)
        if record.defect == "black":
            assert arr.mean() < 8
        elif record.defect == "overexposed":
            stats = exposure_stats(arr)
            assert stats["clip_hi_ratio"] > 0.5
            assert arr.mean() > 230


def test_near_duplicate_clusters_are_phash_close(tmp_path: Path) -> None:
    report = generate(n=40, out_dir=tmp_path / "out", seed=21, dup_ratio=0.25)
    assert report.clusters, "generator produced no duplicate clusters"
    distances: list[int] = []
    for members in report.clusters.values():
        hashes = [phash_from_path(report.records[index].path) for index in members]
        distances.extend(hamming(hashes[0], digest) for digest in hashes[1:])
    assert distances
    # calibrated on this generator: pairs sit at <= 8 bits, tail up to ~14
    assert min(distances) <= 6
    assert sum(1 for d in distances if d <= 8) / len(distances) >= 0.75


def test_low_resolution_defect_is_small(tmp_path: Path) -> None:
    report = generate(
        n=30, out_dir=tmp_path / "out", seed=31, defect_ratio=0.6, defect_kinds=("low_resolution",)
    )
    small = [r for r in report.records if r.defect == "low_resolution"]
    assert small
    assert all(min(r.width, r.height) < 256 for r in small)


def test_wrong_label_defect_differs_from_truth(tmp_path: Path) -> None:
    report = generate(
        n=40, out_dir=tmp_path / "out", seed=41, defect_ratio=0.6, defect_kinds=("wrong_label",)
    )
    wrong = [r for r in report.records if r.defect == "wrong_label"]
    assert wrong
    assert all(r.label != r.true_label for r in wrong)


def test_exposure_gain_brightens_the_batch(tmp_path: Path) -> None:
    normal = generate(n=16, out_dir=tmp_path / "n", seed=51, defect_ratio=0.0)
    bright = generate(n=16, out_dir=tmp_path / "b", seed=51, defect_ratio=0.0, exposure_gain=1.4)

    def mean_luma(records) -> float:
        values = []
        for record in records:
            with Image.open(record.path) as img:
                values.append(np.asarray(img.convert("L"), dtype=np.float64).mean())
        return float(np.mean(values))

    assert mean_luma(bright.records) > mean_luma(normal.records) + 10


def test_label_weights_shift_the_class_mix(tmp_path: Path) -> None:
    labels = ("pano", "sport", "night")
    report = generate(
        n=90,
        out_dir=tmp_path / "out",
        seed=61,
        defect_ratio=0.0,
        labels=labels,
        label_weights=[0.9, 0.05, 0.05],
    )
    counts: dict[str, int] = {}
    for record in report.records:
        counts[record.true_label] = counts.get(record.true_label, 0) + 1
    assert counts["pano"] > counts["sport"] + counts["night"]


def test_invalid_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate(n=0, out_dir=tmp_path / "x")
    with pytest.raises(ValueError):
        generate(n=5, out_dir=tmp_path / "y", label_weights=[1.0])


def test_render_base_has_texture() -> None:
    rng = np.random.default_rng(0)
    image = render_base(rng, "pano", 128, 96)
    assert image.shape == (96, 128, 3)
    assert image.min() >= 0 and image.max() <= 255
    # a flat canvas would make the sharpness metric meaningless
    assert float(np.abs(np.diff(image.mean(axis=2), axis=1)).mean()) > 0.5
    assert "pano" in CLASS_PROFILES
