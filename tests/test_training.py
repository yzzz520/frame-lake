"""Tests for the training harness: shapes, sampling, metrics, determinism.

No real training run here — two epochs on a handful of synthetic images would only
test wall-clock luck. The end-to-end numbers live in
``docs/training-experiment.md``, produced by ``python training/experiment.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="training extra not installed")

from training.dataset import (  # noqa: E402
    FrameDataset,
    Sample,
    build_transforms,
    label_map,
    read_samples,
    write_samples,
)
from training.model import SmallCNN, build_model, count_parameters  # noqa: E402
from training.train import macro_f1, set_determinism  # noqa: E402


def _samples(make_image, tmp_path: Path, count: int = 6) -> list[Sample]:
    labels = ("pano", "sport", "night")
    rows: list[Sample] = []
    for index in range(count):
        path = make_image(
            tmp_path / "imgs",
            f"s{index}.png",
            seed=index,
            color=(30 + 30 * index, 110, 160),
            noise=40.0,
        )
        rows.append(
            Sample(
                frame_id=index + 1,
                path=str(path),
                label=labels[index % len(labels)],
                split="train",
                quality_gate="pass",
                bucket="A",
            )
        )
    return rows


def test_sample_list_roundtrip(tmp_path: Path, make_image) -> None:
    samples = _samples(make_image, tmp_path)
    target = tmp_path / "list.jsonl"
    assert write_samples(target, samples) == len(samples)
    restored = read_samples(target)
    assert [s.as_dict() for s in restored] == [s.as_dict() for s in samples]


def test_label_map_is_sorted_and_stable() -> None:
    samples = [
        Sample(frame_id=1, path="a", label="sport", split="train"),
        Sample(frame_id=2, path="b", label="pano", split="train"),
        Sample(frame_id=3, path="c", label="pano", split="val"),
    ]
    mapping = label_map(samples)
    assert list(mapping) == ["pano", "sport"]
    assert mapping["pano"] == 0 and mapping["sport"] == 1


def test_dataset_returns_tensor_and_label(tmp_path: Path, make_image) -> None:
    samples = _samples(make_image, tmp_path)
    mapping = label_map(samples)
    dataset = FrameDataset(samples, mapping, image_size=48, train=False)
    assert len(dataset) == len(samples)
    tensor, label, frame_id = dataset[0]
    assert tensor.shape == (3, 48, 48)
    assert tensor.dtype == torch.float32
    assert 0 <= label < len(mapping)
    assert frame_id == samples[0].frame_id


def test_dataset_rejects_unknown_labels(tmp_path: Path, make_image) -> None:
    samples = _samples(make_image, tmp_path, count=2)
    with pytest.raises(KeyError):
        FrameDataset(samples, {"pano": 0}, image_size=32)


def test_dataset_survives_corrupt_file(tmp_path: Path, make_image) -> None:
    samples = _samples(make_image, tmp_path, count=2)
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    samples[1] = Sample(
        frame_id=samples[1].frame_id, path=str(broken), label=samples[1].label, split="train"
    )
    dataset = FrameDataset(samples, label_map(samples), image_size=32)
    tensor, _label, _frame_id = dataset[1]
    assert torch.count_nonzero(tensor) == 0  # black placeholder, not a crash


def test_train_transforms_change_shape_only(tmp_path: Path, make_image) -> None:
    transform = build_transforms(64, train=True)
    path = make_image(tmp_path, "t.png", color=(90, 100, 110), noise=30.0)
    from PIL import Image

    with Image.open(path) as image:
        tensor = transform(image.convert("RGB"))
    assert tensor.shape == (3, 64, 64)
    assert float(tensor.mean()) == pytest.approx(0.0, abs=1.5)


def test_model_forward_shape_and_parameter_budget() -> None:
    model = SmallCNN(num_classes=5)
    parameters = count_parameters(model)
    assert parameters < 5_000_000, "keep the model small enough to train on CPU"
    assert parameters > 10_000
    output = model(torch.zeros(2, 3, 64, 64))
    assert output.shape == (2, 5)


def test_model_rejects_bad_input() -> None:
    model = SmallCNN(num_classes=3)
    with pytest.raises(ValueError):
        model(torch.zeros(2, 64, 64))
    with pytest.raises(ValueError):
        model(torch.zeros(2, 4, 32, 32))
    with pytest.raises(ValueError):
        SmallCNN(num_classes=1)


def test_two_classes_only() -> None:
    model = build_model(num_classes=2, width=8)
    assert model(torch.zeros(1, 3, 32, 32)).shape == (1, 2)


def test_macro_f1_perfect_and_partial() -> None:
    score, per_class = macro_f1([0, 1, 2, 1], [0, 1, 2, 1], num_classes=3)
    assert score == pytest.approx(1.0)
    assert per_class == [1.0, 1.0, 1.0]

    # truths [0, 1, 2, 1] vs predictions [0, 1, 0, 1]:
    #   class 0: TP 1, FP 1 (the 3rd item), FN 0 -> F1 = 2/3
    #   class 1: TP 2, FP 0, FN 0               -> F1 = 1
    #   class 2: never predicted                -> F1 = 0
    score, per_class = macro_f1([0, 1, 2, 1], [0, 1, 0, 1], num_classes=3)
    assert per_class[0] == pytest.approx(2 / 3, abs=1e-6)
    assert per_class[1] == pytest.approx(1.0, abs=1e-6)
    assert per_class[2] == 0.0
    assert score == pytest.approx((2 / 3 + 1.0 + 0.0) / 3, abs=1e-6)


def test_macro_f1_ignores_absent_classes_in_denominator_only_by_zero() -> None:
    score, per_class = macro_f1([0, 0], [0, 0], num_classes=4)
    assert per_class[0] == pytest.approx(1.0)
    assert per_class[1:] == [0.0, 0.0, 0.0]
    assert score == pytest.approx(0.25)


def test_subset_accuracy_from_predictions() -> None:
    from training.train import Evaluation

    evaluation = Evaluation(
        accuracy=0.5,
        macro_f1=0.4,
        per_class_f1={"a": 0.5},
        predictions={1: 0, 2: 1, 3: 0, 4: 1},
        labels={1: 0, 2: 1, 3: 1, 4: 0},
        items=4,
    )
    assert evaluation.accuracy_on([1, 2]) == pytest.approx(1.0)
    assert evaluation.accuracy_on([3, 4]) == pytest.approx(0.0)
    assert evaluation.accuracy_on([99]) is None


def test_set_determinism_reproduces_model_weights() -> None:
    set_determinism(7)
    first = SmallCNN(num_classes=4, width=8)
    set_determinism(7)
    second = SmallCNN(num_classes=4, width=8)
    for left, right in zip(first.parameters(), second.parameters()):
        assert torch.equal(left, right)
    assert math.isclose(float(first.classifier[-1].weight.sum()), float(second.classifier[-1].weight.sum()))


def test_one_epoch_training_moves_loss(tmp_path: Path, make_image) -> None:
    """A minimal real step: forward/backward on 4 images, loss finite and positive."""
    from training.train import build_loader, evaluate, set_determinism

    samples = _samples(make_image, tmp_path, count=4)
    mapping = label_map(samples)
    set_determinism(0)
    model = build_model(num_classes=len(mapping), width=8, seed=0)
    loader = build_loader(samples, mapping, image_size=32, batch_size=4, train=True, seed=0)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    batch = next(iter(loader))
    logits = model(batch[0])
    loss = criterion(logits, batch[1])
    loss.backward()
    optimiser.step()
    assert 0.0 < float(loss.item()) < 10.0
    evaluation = evaluate(model, loader, {index: label for label, index in mapping.items()})
    assert 0.0 <= evaluation.accuracy <= 1.0
    assert len(evaluation.predictions) == len(samples)


def test_noise_injection_is_deterministic_and_bounded(tmp_path: Path, make_image) -> None:
    from training.experiment import add_label_noise

    samples = _samples(make_image, tmp_path, count=20)
    first = add_label_noise(samples, fraction=0.5, seed=3)
    second = add_label_noise(samples, fraction=0.5, seed=3)
    assert [s.label for s in first] == [s.label for s in second]
    changed = sum(1 for a, b in zip(samples, first) if a.label != b.label)
    assert 0 < changed < len(samples)
    # labels always stay inside the original label set
    assert {s.label for s in first} <= {s.label for s in samples}


def test_legacy_copies_are_degraded_and_labelled(tmp_path: Path, make_image) -> None:
    from framelake.synth import generate
    from training.experiment import make_legacy_copies

    report = generate(n=16, out_dir=tmp_path / "corpus", seed=5, dup_ratio=0.1, defect_ratio=0.0)
    mapping = make_legacy_copies(report, tmp_path / "legacy", fraction=0.5, seed=7)
    assert mapping, "expected at least one legacy copy"
    for path, label in mapping.items():
        assert Path(path).exists()
        assert label in {record.label for record in report.records}
    # copies must be more blurred than their parents (that is what the gate rejects)
    from framelake.quality.scorers import laplacian_variance

    from framelake.ingest.media import load_image_gray

    parent_vars = [
        laplacian_variance(load_image_gray(record.path)) for record in report.records
    ]
    copy_vars = [laplacian_variance(load_image_gray(path)) for path in list(mapping)[:5]]
    assert np.mean(copy_vars) < np.mean(parent_vars)
