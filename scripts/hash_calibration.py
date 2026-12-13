"""Calibrate the dedup thresholds on the synthetic corpus.

Why this exists: the dedup thresholds decide both "how many duplicates do we catch"
and "how many unrelated frames do we falsely merge". They are not judgement calls,
so they are measured.

The generator gives ground truth (which frames belong to which injected burst), so
this script reports, for a range of thresholds, the duplicate-pair recall and the
false-merge count — first for the pHash alone, then fused with the 64-dim DCT
descriptor (``hamming <= 8`` **or** ``cosine >= c``). Its output is what
`docs/benchmark.md` quotes.

Usage
-----
    python scripts/hash_calibration.py [--seeds 8] [--n 60] [--fused]

Runs offline; writes its corpus under `var/calibration/` and prints the tables.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from framelake.dedup.descriptor import cosine, descriptor_from_path
from framelake.dedup.phash import hamming, phash_from_path
from framelake.synth import generate

COSINE_THRESHOLDS = [0.975, 0.98, 0.985, 0.99, 0.995]


@dataclass
class Counts:
    intra: int = 0
    intra_hit: int = 0
    inter: int = 0
    inter_hit: int = 0


@dataclass
class PairTable:
    """All pairs once, so several thresholds can be scored without recomputing."""

    intra: list[tuple[int, float]] = field(default_factory=list)
    inter: list[tuple[int, float]] = field(default_factory=list)

    def score_hamming(self, threshold: int) -> Counts:
        return Counts(
            intra=len(self.intra),
            intra_hit=sum(1 for distance, _ in self.intra if distance <= threshold),
            inter=len(self.inter),
            inter_hit=sum(1 for distance, _ in self.inter if distance <= threshold),
        )

    def score_fused(self, threshold: int, cosine_threshold: float) -> Counts:
        return Counts(
            intra=len(self.intra),
            intra_hit=sum(
                1
                for distance, similarity in self.intra
                if distance <= threshold or similarity >= cosine_threshold
            ),
            inter=len(self.inter),
            inter_hit=sum(
                1
                for distance, similarity in self.inter
                if distance <= threshold or similarity >= cosine_threshold
            ),
        )


def build_corpus(seeds: int, n: int, workdir: Path) -> dict[str, str]:
    """Map path -> truth cluster id (empty string for non-clustered frames)."""
    truth: dict[str, str] = {}
    for seed in range(seeds):
        out = workdir / f"seed{seed:02d}"
        # defect_ratio=0: this measurement is about hashing, not the gate.
        report = generate(n=n, out_dir=out, seed=101 + seed, dup_ratio=0.3, defect_ratio=0.0)
        for record in report.records:
            # Cluster ids restart in every batch, so scope them by batch.
            truth[record.path] = (
                f"batch{seed}:{record.cluster_id}" if record.cluster_id else ""
            )
    return truth


def collect_pairs(truth: dict[str, str], with_descriptor: bool) -> PairTable:
    hashes = {path: phash_from_path(path) for path in truth}
    descriptors = (
        {path: descriptor_from_path(path) for path in truth} if with_descriptor else {}
    )
    paths = sorted(hashes)
    table = PairTable()
    for i, left in enumerate(paths):
        for right in paths[i + 1 :]:
            distance = hamming(hashes[left], hashes[right])
            similarity = cosine(descriptors[left], descriptors[right]) if with_descriptor else 0.0
            same_cluster = bool(truth[left]) and truth[left] == truth[right]
            target = table.intra if same_cluster else table.inter
            target.append((distance, similarity))
    return table


def _print_hamming(table: PairTable, thresholds: list[int]) -> None:
    header = (
        f"{'threshold':>9} {'dup pairs merged':>18} {'pair recall':>12} "
        f"{'false merges':>13} {'false rate':>11}"
    )
    print(header)
    print("-" * len(header))
    for threshold in thresholds:
        counts = table.score_hamming(threshold)
        recall = counts.intra_hit / counts.intra if counts.intra else 0.0
        false_rate = counts.inter_hit / counts.inter if counts.inter else 0.0
        print(
            f"{threshold:>9} {counts.intra_hit:>10}/{counts.intra:<7} {recall:>11.1%} "
            f"{counts.inter_hit:>13} {false_rate:>10.3%}"
        )


def _print_fused(table: PairTable, hamming_threshold: int) -> None:
    header = (
        f"{'cosine':>8} {'dup pairs merged':>18} {'pair recall':>12} "
        f"{'false merges':>13} {'false rate':>11}"
    )
    print(header)
    print("-" * len(header))
    for cosine_threshold in COSINE_THRESHOLDS:
        counts = table.score_fused(hamming_threshold, cosine_threshold)
        recall = counts.intra_hit / counts.intra if counts.intra else 0.0
        false_rate = counts.inter_hit / counts.inter if counts.inter else 0.0
        print(
            f"{cosine_threshold:>8.3f} {counts.intra_hit:>10}/{counts.intra:<7} {recall:>11.1%} "
            f"{counts.inter_hit:>13} {false_rate:>10.3%}"
        )


def _print_pair_distribution(table: PairTable) -> None:
    intra = np.array([distance for distance, _ in table.intra])
    inter = np.array([distance for distance, _ in table.inter])
    intra_cos = np.array([similarity for _, similarity in table.intra])
    inter_cos = np.array([similarity for _, similarity in table.inter])
    print()
    print("distributions")
    print(f"  hamming  intra: min={intra.min():>3} p95={np.percentile(intra, 95):>5.1f} max={intra.max():>3}")
    print(f"  hamming  inter: min={inter.min():>3} p1={np.percentile(inter, 1):>5.1f} median={np.median(inter):>5.1f}")
    print(f"  cosine   intra: min={intra_cos.min():.4f} median={np.median(intra_cos):.4f}")
    print(f"  cosine   inter: max={inter_cos.max():.4f} p99={np.percentile(inter_cos, 99):.4f} median={np.median(inter_cos):.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--workdir", type=str, default="var/calibration")
    parser.add_argument("--keep", action="store_true", help="keep the generated corpus")
    parser.add_argument(
        "--hamming", type=int, default=8, help="hamming threshold used by the fused table"
    )
    args = parser.parse_args()

    workdir = Path(args.workdir)
    if workdir.exists() and not args.keep:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    print(f"generating {args.seeds} batches of {args.n} assets under {workdir} ...")
    truth = build_corpus(args.seeds, args.n, workdir)
    clustered = len([1 for value in truth.values() if value])
    print(f"frames: {len(truth)} (in injected bursts: {clustered})")

    table = collect_pairs(truth, with_descriptor=True)
    print()
    print("== pHash only (Hamming over 64 bits) ==")
    _print_hamming(table, [4, 6, 8, 10, 12, 14, 16])
    print()
    print(f"== fused: hamming <= {args.hamming} OR cosine >= c (64-dim DCT descriptor) ==")
    _print_fused(table, args.hamming)
    _print_pair_distribution(table)
    print()
    print(
        f"Shipped defaults: FRAMELAKE_PHASH_HAMMING_THRESHOLD={args.hamming}, "
        "FRAMELAKE_DESCRIPTOR_COSINE_THRESHOLD=0.99."
    )

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
