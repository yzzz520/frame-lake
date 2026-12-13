"""The dirty-vs-clean data-quality experiment.

One command builds the corpus, both training arms and one shared clean test set,
then trains the same model for N seeds per arm and prints the comparison table::

    python training/experiment.py                       # 3 seeds x 2 arms
    python training/experiment.py --seeds 0,1,2 --epochs 8
    python training/experiment.py --quick               # smoke-sized, seconds
    python training/experiment.py --check-determinism   # replays one arm/seed

Design (why the numbers mean something)
---------------------------------------
* **One shared test set.** Test items come from the *clean* arm only: quality-gated
  and grouped-split, so no test item has a near-duplicate anywhere in the clean
  training set (`assert_no_leakage` proves it). Both arms are scored on exactly the
  same files, so any difference is attributable to the training data.
* **Dirty arm = "no governance".** Its training set is a frame-level random split of
  *everything* that has a label: blurry frames, clipped frames, wrong labels and
  duplicate bursts included. Duplicates are scattered across the split, so
  near-duplicates of test frames land in the dirty training set — which is exactly
  the failure mode `docs/benchmark.md` §5 quantifies as a 31.46 % leak rate.
* **Three seeds per arm.** Single-run differences of 1-2 points are inside the
  noise of a 200-image test set; the report gives mean and standard deviation.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# `python training/experiment.py` puts training/ on sys.path, not the repo root,
# so both the package root (for `import training.*`) and src/ (for `framelake`) are
# added explicitly. `python -m training.experiment` works without this, but the
# documented one-liner must too.
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from framelake.config import get_settings  # noqa: E402
from framelake.db.models import Frame, Label, QualityReport  # noqa: E402
from framelake.db.session import (  # noqa: E402
    create_all,
    get_engine,
    make_session_factory,
    session_scope,
)
from framelake.dedup.cluster import run_dedup  # noqa: E402
from framelake.dedup.phash import hamming  # noqa: E402
from framelake.ingest.scanner import ingest_directory  # noqa: E402
from framelake.pipeline import attach_labels, labels_from_synth_manifest  # noqa: E402
from framelake.quality.gate import run_quality_gate  # noqa: E402
from framelake.split.group_split import (  # noqa: E402
    SplitItem,
    assert_no_leakage,
    group_split,
    leakage_report,
)

from training.dataset import Sample, write_samples  # noqa: E402
from training.train import TrainingResult, train_model  # noqa: E402

from sqlalchemy import select  # noqa: E402

# Five of the generator's seven scene classes: enough to be a real classification
# problem, few enough that ~1000 images give every class a usable support set.
EXPERIMENT_LABELS: tuple[str, ...] = ("pano", "portrait", "sport", "night", "landscape")
CORPUS_SEED = 4242
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
WIDTH = 24
NEAR_DUP_THRESHOLD = 8
# Arm names in report order. `dirty_matched` is the volume control: the dirty
# composition subsampled to the clean arm size, so quality is the only difference.
ARMS: tuple[str, ...] = ("dirty", "clean", "dirty_matched")
LABEL_NOISE_FRACTION = 0.15


@dataclass(slots=True)
class Arm:
    name: str
    train: list[Sample] = field(default_factory=list)
    val: list[Sample] = field(default_factory=list)

    @property
    def train_paths(self) -> dict[int, str]:
        return {sample.frame_id: sample.path for sample in self.train}


@dataclass(slots=True)
class Corpus:
    root: Path
    test: list[Sample]
    arms: dict[str, Arm]
    polluted_test_ids: list[int]
    split_report: dict[str, Any]
    counts: dict[str, Any]

    @property
    def unpolluted_test_ids(self) -> list[int]:
        """Test items whose scene never appears in the dirty training set.

        This is the fair-comparison subset: neither arm has seen these scenes, so a
        difference here is a data-quality effect rather than memorisation.
        """
        polluted = set(self.polluted_test_ids)
        return [sample.frame_id for sample in self.test if sample.frame_id not in polluted]


def _label_of(row: Any) -> str:
    return str(row or "unknown")


def build_corpus(
    root: str | Path,
    n: int = 2000,
    seed: int = CORPUS_SEED,
    quick: bool = False,
) -> Corpus:
    """Generate material, run it through the pipeline, and derive both arms."""
    from framelake.synth import generate

    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    db_path = base / "experiment.db"
    if db_path.exists():
        db_path.unlink()

    images_dir = base / "corpus"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    report = generate(
        n=n,
        out_dir=images_dir,
        seed=seed,
        # short side 288 > FRAMELAKE_MIN_SIDE_PX (256), so the *clean* arm is not
        # empty because every frame fails the resolution gate
        size=(384, 288),
        dup_ratio=0.18,
        defect_ratio=0.30,
        labels=EXPERIMENT_LABELS,
    )

    engine = get_engine(f"sqlite:///{db_path.as_posix()}")
    create_all(engine)
    legacy_mapping = make_legacy_copies(report, images_dir.parent / "corpus_legacy", seed=seed)
    with session_scope(make_session_factory(engine)) as session:
        ingest_directory(session, report.out_dir)
        if legacy_mapping:
            ingest_directory(session, images_dir.parent / "corpus_legacy")
        labels = labels_from_synth_manifest(Path(report.out_dir) / "synth_manifest.json")
        labels.update(legacy_mapping)
        attach_labels(session, labels)
        run_quality_gate(session)
        run_dedup(session)
        session.flush()

        rows = session.execute(
            select(
                Frame.id,
                Frame.path,
                Frame.phash,
                Frame.group_id,
                QualityReport.gate,
                QualityReport.bucket,
                Label.label,
            )
            .join(QualityReport, QualityReport.frame_id == Frame.id)
            .outerjoin(Label, (Label.frame_id == Frame.id) & (Label.task == "scene"))
            .order_by(Frame.id)
        ).all()

    all_samples: list[Sample] = []
    gated: list[SplitItem] = []
    phash_of: dict[int, str] = {}
    for frame_id, path, phash, group_id, gate, bucket, label in rows:
        sample = Sample(
            frame_id=int(frame_id),
            path=str(path),
            label=_label_of(label),
            split="unassigned",
            quality_gate=str(gate),
            bucket=str(bucket),
        )
        all_samples.append(sample)
        phash_of[int(frame_id)] = str(phash or "")
        if gate == "pass":
            gated.append(
                SplitItem(
                    frame_id=int(frame_id),
                    group_id=str(group_id or f"single:{frame_id}"),
                    label=sample.label,
                    bucket=str(bucket),
                    phash=str(phash or ""),
                )
            )

    # ---- clean arm: gated + grouped split --------------------------------
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    clean_outcome = group_split(gated, ratios=ratios, seed=1234)
    clean_leak = leakage_report(clean_outcome, phash_of, threshold=NEAR_DUP_THRESHOLD)
    assert_no_leakage(clean_outcome, phash_of, threshold=NEAR_DUP_THRESHOLD)

    by_id = {sample.frame_id: sample for sample in all_samples}
    test_ids = list(clean_outcome.splits["test"])
    test_samples = [
        Sample(**{**by_id[fid].as_dict(), "split": "test"}) for fid in test_ids
    ]
    clean_train = [
        Sample(**{**by_id[fid].as_dict(), "split": "train"})
        for fid in clean_outcome.splits["train"]
    ]
    clean_val = [
        Sample(**{**by_id[fid].as_dict(), "split": "val"})
        for fid in clean_outcome.splits["val"]
    ]

    # ---- dirty arm: frame-level random split of everything --------------
    pool = [sample for sample in all_samples if sample.frame_id not in set(test_ids)]
    rng = random.Random(seed)
    rng.shuffle(pool)
    n_val = max(20, int(round(len(pool) * 0.12)))
    dirty_val = [Sample(**{**s.as_dict(), "split": "val"}) for s in pool[:n_val]]
    dirty_train = add_label_noise(
        [Sample(**{**s.as_dict(), "split": "train"}) for s in pool[n_val:]],
        fraction=LABEL_NOISE_FRACTION,
        seed=seed + 77,
    )

    # ---- volume control: same composition as dirty, subsampled ----------
    # The dirty arm simply has more samples (it keeps the rejected frames), so a
    # win could be a volume effect rather than a quality effect. Subsampling it to
    # the clean arm's size isolates the two: clean vs dirty_matched is a
    # quality-only comparison at equal budget.
    matched_rng = random.Random(seed + 31)
    matched_train = list(dirty_train)
    matched_rng.shuffle(matched_train)
    matched_train = matched_train[: len(clean_train)]

    # ---- which test items are contaminated by the dirty training set? ---
    dirty_train_hashes = [phash_of[s.frame_id] for s in dirty_train if phash_of.get(s.frame_id)]
    polluted: list[int] = []
    for sample in test_samples:
        digest = phash_of.get(sample.frame_id, "")
        if not digest:
            continue
        if any(hamming(digest, other) <= NEAR_DUP_THRESHOLD for other in dirty_train_hashes):
            polluted.append(sample.frame_id)

    counts = {
        "generated": report.n,
        "labelled_frames": len(all_samples),
        "gated_frames": len(gated),
        "rejected_by_gate": len(all_samples) - len(gated),
        "injected": dict(sorted(report.defect_counts.items())),
        "legacy_copies": len(legacy_mapping),
        "dirty_label_noise": LABEL_NOISE_FRACTION,
        "classes": dict(sorted(report_class_counts(all_samples).items())),
        "clean": {
            "train": len(clean_train),
            "val": len(clean_val),
            "test": len(test_samples),
            "groups": len({item.group_id for item in gated}),
        },
        "dirty": {"train": len(dirty_train), "val": len(dirty_val), "test": len(test_samples)},
        "dirty_matched": {
            "train": len(matched_train),
            "val": len(dirty_val),
            "test": len(test_samples),
        },
    }

    corpus = Corpus(
        root=base,
        test=test_samples,
        arms={
            "clean": Arm(name="clean", train=clean_train, val=clean_val),
            "dirty": Arm(name="dirty", train=dirty_train, val=dirty_val),
            "dirty_matched": Arm(name="dirty_matched", train=matched_train, val=dirty_val),
        },
        polluted_test_ids=sorted(polluted),
        split_report={
            "clean": clean_outcome.as_dict(),
            "clean_leakage": {
                "leak_rate": round(clean_leak["leak_rate"], 4),
                "shared_groups": clean_leak["n_shared_groups"],
                "neighbor_leaks": clean_leak["n_neighbor_leaks"],
            },
            "dirty_leak_rate": round(len(polluted) / len(test_samples), 4) if test_samples else 0.0,
        },
        counts=counts,
    )

    manifests = base / "manifests"
    write_samples(manifests / "test.jsonl", test_samples)
    for arm in corpus.arms.values():
        write_samples(manifests / f"{arm.name}_train.jsonl", arm.train)
        write_samples(manifests / f"{arm.name}_val.jsonl", arm.val)
    (base / "corpus_summary.json").write_text(
        json.dumps(
            {"counts": counts, "split": corpus.split_report, "polluted_test_items": len(polluted)},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return corpus


def report_class_counts(samples: Sequence[Sample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return counts


def make_legacy_copies(
    report: Any, out_dir: Path, fraction: float = 0.35, seed: int = 99
) -> dict[str, str]:
    """Create degraded second copies of some frames, as an unmanaged team would have.

    Why this exists: without it the "polluted test subset" is empty by construction.
    The clean arm's test split is group-disjoint, so every near-duplicate of a test
    frame sits *inside* the test split and can never appear in training. Real
    corpora are not that tidy: the same scene is often stored twice, and the bad
    copy (blurry, clipped) is exactly the one an ungoverned pipeline trains on while
    the good copy is used for evaluation.

    These copies are heavy-degraded on purpose so the quality gate rejects them:
    they only ever enter the dirty arm.

    Returns ``{copy_path: label}`` (same label as the parent).
    """
    from PIL import Image

    from framelake.synth import _box_blur

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    candidates = [record for record in report.records if record.defect is None]
    if not candidates:
        return {}
    chosen = rng.sample(candidates, k=max(1, int(round(len(candidates) * fraction))))
    mapping: dict[str, str] = {}
    for offset, record in enumerate(sorted(chosen, key=lambda item: item.index)):
        with Image.open(record.path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float64)
            degraded = _box_blur(array, radius=6) * 0.55 + 60.0
            target = out_dir / f"legacy_{offset:05d}.png"
            Image.fromarray(np.clip(degraded, 0, 255).astype(np.uint8), mode="RGB").save(target)
        mapping[str(target.resolve())] = record.label
    return mapping


def add_label_noise(
    samples: Sequence[Sample], fraction: float, seed: int
) -> list[Sample]:
    """Flip a deterministic fraction of labels — the "no label QC" handicap.

    Applied to the *dirty* arm only, and to its training split only: an ungoverned
    dataset has annotation errors, a governed one has an audit (`quality/labels.py`).
    """
    rng = random.Random(seed)
    labels = sorted({sample.label for sample in samples})
    noisy: list[Sample] = []
    for sample in samples:
        flipped = sample
        if len(labels) > 1 and rng.random() < fraction:
            alternatives = [label for label in labels if label != sample.label]
            flipped = Sample(
                **{**sample.as_dict(), "label": rng.choice(alternatives)}  # type: ignore[arg-type]
            )
        noisy.append(flipped)
    return noisy


def run_arm(
    corpus: Corpus, arm_name: str, seed: int, quick: bool = False, log: bool = False
) -> TrainingResult:
    arm = corpus.arms[arm_name]
    epochs = 2 if quick else EPOCHS
    return train_model(
        scenario=arm_name,
        seed=seed,
        train_samples=arm.train,
        val_samples=arm.val,
        test_samples=corpus.test,
        image_size=64 if quick else IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        epochs=epochs,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        width=WIDTH,
        log=log,
    )


def summarize(
    results: Sequence[TrainingResult],
    polluted_ids: Sequence[int],
    unpolluted_ids: Sequence[int] = (),
) -> dict[str, Any]:
    """Mean and std across seeds, per arm, with the two test subsets split out.

    ``polluted_ids`` are the test items whose scene also appears in the dirty
    training set; ``unpolluted_ids`` are the rest. The unpolluted subset is the
    fair comparison (neither arm has seen those scenes); the polluted subset is
    where a leaking arm can look better by memorisation.
    """
    summary: dict[str, Any] = {}
    for arm_name in ARMS:
        rows = [r for r in results if r.scenario == arm_name]
        if not rows:
            continue
        accuracies = [r.test.accuracy for r in rows if r.test]
        f1s = [r.test.macro_f1 for r in rows if r.test]
        val_accuracies = [r.val.accuracy for r in rows if r.val]
        polluted = [
            value
            for value in (r.test.accuracy_on(polluted_ids) for r in rows if r.test)
            if value is not None
        ]
        unpolluted = [
            value
            for value in (r.test.accuracy_on(unpolluted_ids) for r in rows if r.test)
            if value is not None
        ]
        summary[arm_name] = {
            "runs": len(rows),
            "test_accuracy_mean": _mean(accuracies),
            "test_accuracy_std": _std(accuracies),
            "test_macro_f1_mean": _mean(f1s),
            "test_macro_f1_std": _std(f1s),
            "val_accuracy_mean": _mean(val_accuracies),
            "val_minus_test": _mean([v - a for v, a in zip(val_accuracies, accuracies)]),
            "polluted_accuracy_mean": _mean(polluted) if polluted else None,
            "polluted_items": len(polluted_ids),
            "unpolluted_accuracy_mean": _mean(unpolluted) if unpolluted else None,
            "unpolluted_items": len(unpolluted_ids),
            "val_minus_unpolluted": _mean(
                [v - u for v, u in zip(val_accuracies, unpolluted)]
            )
            if unpolluted
            else None,
            "seconds_mean": _mean([r.seconds for r in rows]),
            "parameters": rows[0].parameters,
            "epochs": rows[0].epochs,
            "per_seed": [
                {
                    "seed": r.seed,
                    "test_accuracy": round(r.test.accuracy, 4) if r.test else None,
                    "test_macro_f1": round(r.test.macro_f1, 4) if r.test else None,
                    "val_accuracy": round(r.val.accuracy, 4) if r.val else None,
                    "train_accuracy": round(r.train.accuracy, 4) if r.train else None,
                    "polluted_accuracy": _rounded(r.test.accuracy_on(polluted_ids) if r.test else None),
                    "unpolluted_accuracy": _rounded(
                        r.test.accuracy_on(unpolluted_ids) if r.test else None
                    ),
                    "seconds": round(r.seconds, 2),
                }
                for r in sorted(rows, key=lambda item: item.seed)
            ],
        }
    if "clean" in summary and "dirty_matched" in summary:
        summary["delta_matched"] = {
            "test_accuracy": _diff(
                summary["clean"]["test_accuracy_mean"],
                summary["dirty_matched"]["test_accuracy_mean"],
            ),
            "unpolluted_accuracy": _diff(
                summary["clean"]["unpolluted_accuracy_mean"],
                summary["dirty_matched"]["unpolluted_accuracy_mean"],
            ),
            "polluted_accuracy": _diff(
                summary["clean"]["polluted_accuracy_mean"],
                summary["dirty_matched"]["polluted_accuracy_mean"],
            ),
        }
    if "dirty" in summary and "clean" in summary:
        summary["delta"] = {
            "test_accuracy": round(
                summary["clean"]["test_accuracy_mean"] - summary["dirty"]["test_accuracy_mean"], 4
            ),
            "test_macro_f1": round(
                summary["clean"]["test_macro_f1_mean"] - summary["dirty"]["test_macro_f1_mean"], 4
            ),
            "unpolluted_accuracy": _diff(
                summary["clean"]["unpolluted_accuracy_mean"],
                summary["dirty"]["unpolluted_accuracy_mean"],
            ),
            "polluted_accuracy": _diff(
                summary["clean"]["polluted_accuracy_mean"],
                summary["dirty"]["polluted_accuracy_mean"],
            ),
            "val_minus_unpolluted": _diff(
                summary["clean"]["val_minus_unpolluted"], summary["dirty"]["val_minus_unpolluted"]
            ),
        }
    return summary


def _rounded(value: float | None) -> float | None:
    return round(float(value), 4) if value is not None else None


def _diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return round(float(left) - float(right), 4)


def _mean(values: Sequence[float]) -> float | None:
    return round(float(statistics.fmean(values)), 4) if values else None


def _std(values: Sequence[float]) -> float | None:
    return round(float(statistics.pstdev(values)), 4) if len(values) > 1 else None


def format_report(summary: dict[str, Any], corpus: Corpus, seeds: Sequence[int]) -> str:
    lines: list[str] = []
    counts = corpus.counts
    lines.append("corpus")
    lines.append(
        f"  generated={counts['generated']} labelled={counts['labelled_frames']} "
        f"gated={counts['gated_frames']} rejected={counts['rejected_by_gate']}"
    )
    lines.append(f"  classes={counts['classes']}")
    lines.append(f"  injected_defects={counts['injected']}")
    lines.append(
        f"  clean  train/val/test = {counts['clean']['train']}/{counts['clean']['val']}/"
        f"{counts['clean']['test']}  groups={counts['clean']['groups']}"
    )
    lines.append(
        f"  dirty  train/val/test = {counts['dirty']['train']}/{counts['dirty']['val']}/"
        f"{counts['dirty']['test']}"
    )
    lines.append(
        f"  leakage: clean split {corpus.split_report['clean_leakage']}  |  "
        f"dirty: {len(corpus.polluted_test_ids)}/{len(corpus.test)} test items have a "
        f"near-duplicate in dirty train ({corpus.split_report['dirty_leak_rate']:.2%})"
    )
    lines.append("")
    header = (
        f"{'arm':<6} {'seeds':>5} {'test_acc':>14} {'test_macroF1':>16} "
        f"{'unpolluted':>10} {'polluted':>8} {'val_acc':>8} {'val-unpoll':>10} {'sec':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for arm_name in ARMS:
        row = summary.get(arm_name)
        if not row:
            continue
        std = row["test_accuracy_std"]
        acc = f"{row['test_accuracy_mean']:.4f}" + (f"+-{std:.4f}" if std is not None else "")
        f1_std = row["test_macro_f1_std"]
        f1 = f"{row['test_macro_f1_mean']:.4f}" + (f"+-{f1_std:.4f}" if f1_std is not None else "")
        pol = (
            f"{row['polluted_accuracy_mean']:.4f}"
            if row["polluted_accuracy_mean"] is not None
            else "n/a"
        )
        unp = (
            f"{row['unpolluted_accuracy_mean']:.4f}"
            if row["unpolluted_accuracy_mean"] is not None
            else "n/a"
        )
        gap = (
            f"{row['val_minus_unpolluted']:+.4f}"
            if row["val_minus_unpolluted"] is not None
            else "n/a"
        )
        lines.append(
            f"{arm_name:<6} {row['runs']:>5} {acc:>14} {f1:>16} "
            f"{unp:>10} {pol:>8} {row['val_accuracy_mean']:>8.4f} {gap:>10} "
            f"{row['seconds_mean']:>7.2f}"
        )
    lines.append("")
    lines.append(
        "unpolluted = test items whose scene never appears in dirty train (fair comparison); "
        "polluted = test items that do appear there (memorisation shortcut); "
        "val-unpoll = dirty/clean val accuracy minus its own unpolluted test accuracy"
    )
    delta = summary.get("delta")
    if delta:
        lines.append("")
        lines.append(
            f"clean - dirty: test_acc {delta['test_accuracy']:+.4f}  "
            f"macroF1 {delta['test_macro_f1']:+.4f}  "
            f"unpolluted {delta['unpolluted_accuracy'] if delta['unpolluted_accuracy'] is not None else 'n/a'}  "
            f"polluted {delta['polluted_accuracy'] if delta['polluted_accuracy'] is not None else 'n/a'}"
        )
    matched = summary.get("delta_matched")
    if matched:
        lines.append(
            f"clean - dirty_matched (volume control): "
            f"test_acc {matched['test_accuracy']:+.4f}  "
            f"unpolluted {matched['unpolluted_accuracy'] if matched['unpolluted_accuracy'] is not None else 'n/a'}  "
            f"polluted {matched['polluted_accuracy'] if matched['polluted_accuracy'] is not None else 'n/a'}"
        )
    first = summary.get("clean") or summary.get("dirty")
    if first:
        lines.append(
            f"model: SmallCNN width={WIDTH} params={first['parameters']:,} "
            f"epochs={first['epochs']} seeds={list(seeds)}"
        )
    return "\n".join(lines)


def check_determinism(corpus: Corpus, arm: str = "clean", seed: int = 0, quick: bool = True) -> bool:
    """Replay one (arm, seed) pair and compare the metrics exactly."""
    first = run_arm(corpus, arm, seed, quick=quick)
    second = run_arm(corpus, arm, seed, quick=quick)
    same = (
        first.test is not None
        and second.test is not None
        and abs(first.test.accuracy - second.test.accuracy) < 1e-12
        and abs(first.test.macro_f1 - second.test.macro_f1) < 1e-12
        and first.parameters == second.parameters
    )
    print(
        f"determinism check ({arm}, seed={seed}): "
        f"{first.test.accuracy:.6f} vs {second.test.accuracy:.6f} -> "
        f"{'identical' if same else 'DIFFERENT'}"
    )
    return same


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="generated images")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=str, default=None, help="experiment directory")
    parser.add_argument("--quick", action="store_true", help="smoke-sized run")
    parser.add_argument("--check-determinism", action="store_true")
    parser.add_argument("--log", action="store_true", help="print per-epoch progress")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    settings = get_settings()
    root = Path(args.out) if args.out else settings.workspace_dir / "training"
    n = 120 if args.quick else args.n

    print(f"building corpus under {root} (n={n}) ...")
    corpus = build_corpus(root, n=n, quick=args.quick)
    summary_counts = corpus.counts
    print(
        f"corpus ready: labelled={summary_counts['labelled_frames']} "
        f"gated={summary_counts['gated_frames']} test={len(corpus.test)} "
        f"polluted_test={len(corpus.polluted_test_ids)}"
    )

    if args.check_determinism:
        ok = check_determinism(corpus, arm="clean", seed=seeds[0], quick=args.quick)
        return 0 if ok else 1

    global EPOCHS
    EPOCHS = args.epochs if not args.quick else 2

    results: list[TrainingResult] = []
    for arm_name in ("dirty", "dirty_matched", "clean"):
        for seed in seeds:
            print(f"training {arm_name} seed={seed} ...")
            result = run_arm(corpus, arm_name, seed, quick=args.quick, log=args.log)
            results.append(result)
            if result.test:
                print(
                    f"  test_acc={result.test.accuracy:.4f} "
                    f"macroF1={result.test.macro_f1:.4f} "
                    f"val_acc={result.val.accuracy:.4f} "
                    f"({result.seconds:.1f}s)"
                )

    summary = summarize(results, corpus.polluted_test_ids, corpus.unpolluted_test_ids)
    payload = {
        "corpus": summary_counts,
        "split": corpus.split_report,
        "polluted_test_items": len(corpus.polluted_test_ids),
        "unpolluted_test_items": len(corpus.unpolluted_test_ids),
        "summary": summary,
        "results": [result.as_dict() for result in results],
    }
    (root / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    print()
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_report(summary, corpus, seeds))
    print(f"\nresults written to {root / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
