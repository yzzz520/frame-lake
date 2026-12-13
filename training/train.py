"""Deterministic training and evaluation loop.

Determinism
-----------
* ``torch.manual_seed(seed)`` before model construction and before every epoch's
  shuffle generator;
* ``DataLoader(num_workers=0, shuffle=True, generator=<seeded Generator>)`` — no
  worker processes, so there is no worker-seeding race and no per-worker RNG to
  reconcile;
* augmentation randomness uses the global torch RNG, reset at epoch start;
* the model runs on CPU, where conv/batchnorm kernels are deterministic; the
  cudnn flags are set anyway so the same code is safe on a GPU box.

Re-running a ``(scenario, seed)`` pair therefore reproduces the same metrics, which
is verified by ``scripts/reproduce_training.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from training.dataset import FrameDataset, Sample, label_map
from training.model import build_model, count_parameters


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass(slots=True)
class EpochStats:
    epoch: int
    train_loss: float
    train_accuracy: float
    seconds: float


@dataclass(slots=True)
class Evaluation:
    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    predictions: dict[int, int] = field(default_factory=dict)  # frame_id -> predicted
    labels: dict[int, int] = field(default_factory=dict)  # frame_id -> truth
    items: int = 0

    def accuracy_on(self, frame_ids: Sequence[int]) -> float | None:
        """Accuracy restricted to a subset of the evaluated samples."""
        keep = [fid for fid in frame_ids if fid in self.predictions]
        if not keep:
            return None
        hits = sum(1 for fid in keep if self.predictions[fid] == self.labels[fid])
        return hits / len(keep)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "per_class_f1": {k: round(v, 4) for k, v in sorted(self.per_class_f1.items())},
            "items": self.items,
        }


def macro_f1(
    truths: Sequence[int], predictions: Sequence[int], num_classes: int
) -> tuple[float, list[float]]:
    """Macro-averaged F1 over classes, computed from a confusion matrix."""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(truths, predictions):
        confusion[int(truth), int(prediction)] += 1
    f1_scores: list[float] = []
    for index in range(num_classes):
        true_positive = confusion[index, index]
        false_positive = confusion[:, index].sum() - true_positive
        false_negative = confusion[index, :].sum() - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(float(2 * true_positive / denominator) if denominator else 0.0)
    return (float(np.mean(f1_scores)) if f1_scores else 0.0, f1_scores)


def build_loader(
    samples: Sequence[Sample],
    mapping: dict[str, int],
    image_size: int,
    batch_size: int,
    train: bool,
    seed: int,
) -> DataLoader:
    dataset = FrameDataset(samples, mapping, image_size=image_size, train=train)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        generator=generator if train else None,
        drop_last=False,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, index_to_label: dict[int, str]) -> Evaluation:
    model.eval()
    truths: list[int] = []
    predictions: list[int] = []
    frame_ids: list[int] = []
    for inputs, targets, ids in loader:
        logits = model(inputs)
        predicted = logits.argmax(dim=1)
        truths.extend(int(value) for value in targets)
        predictions.extend(int(value) for value in predicted)
        frame_ids.extend(int(value) for value in ids)

    accuracy = float(np.mean([t == p for t, p in zip(truths, predictions)])) if truths else 0.0
    f1, per_class = macro_f1(truths, predictions, num_classes=len(index_to_label))
    return Evaluation(
        accuracy=accuracy,
        macro_f1=f1,
        per_class_f1={index_to_label[i]: value for i, value in enumerate(per_class)},
        predictions={fid: pred for fid, pred in zip(frame_ids, predictions)},
        labels={fid: truth for fid, truth in zip(frame_ids, truths)},
        items=len(truths),
    )


@dataclass(slots=True)
class TrainingResult:
    scenario: str
    seed: int
    predictions_json: str = ""
    epochs: int = 0
    parameters: int = 0
    seconds: float = 0.0
    history: list[EpochStats] = field(default_factory=list)
    train: Evaluation | None = None
    val: Evaluation | None = None
    test: Evaluation | None = None
    label_to_index: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "epochs": self.epochs,
            "parameters": self.parameters,
            "seconds": round(self.seconds, 3),
            "train": self.train.as_dict() if self.train else None,
            "val": self.val.as_dict() if self.val else None,
            "test": self.test.as_dict() if self.test else None,
            "history": [
                {
                    "epoch": item.epoch,
                    "train_loss": round(item.train_loss, 4),
                    "train_accuracy": round(item.train_accuracy, 4),
                    "seconds": round(item.seconds, 3),
                }
                for item in self.history
            ],
        }


def train_model(
    scenario: str,
    seed: int,
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    num_classes: int | None = None,
    image_size: int = 96,
    batch_size: int = 32,
    epochs: int = 8,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    width: int = 32,
    log: bool = False,
) -> TrainingResult:
    """Train one arm for one seed and evaluate the shared clean test set."""
    if not train_samples:
        raise ValueError("training set is empty")
    if num_classes is None:
        num_classes = len({sample.label for sample in train_samples})

    set_determinism(seed)
    mapping = label_map(list(train_samples) + list(val_samples) + list(test_samples))
    index_to_label = {index: label for label, index in mapping.items()}
    model = build_model(num_classes=len(mapping), width=width, seed=seed)
    parameters = count_parameters(model)

    train_loader = build_loader(
        train_samples, mapping, image_size, batch_size, train=True, seed=seed
    )
    eval_batches = batch_size * 2
    val_loader = build_loader(val_samples, mapping, image_size, eval_batches, False, seed)
    test_loader = build_loader(test_samples, mapping, image_size, eval_batches, False, seed)

    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(1, epochs))

    history: list[EpochStats] = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        torch.manual_seed(seed * 1000 + epoch)  # augmentation RNG is per-epoch
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        for inputs, targets, _ids in train_loader:
            optimiser.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimiser.step()
            running_loss += float(loss.item()) * inputs.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += int(inputs.size(0))
        scheduler.step()
        history.append(
            EpochStats(
                epoch=epoch,
                train_loss=running_loss / max(1, seen),
                train_accuracy=correct / max(1, seen),
                seconds=time.perf_counter() - epoch_started,
            )
        )
        if log:
            print(
                f"  epoch {epoch:>2}/{epochs} loss={history[-1].train_loss:.4f} "
                f"train_acc={history[-1].train_accuracy:.3f} ({history[-1].seconds:.1f}s)"
            )
    seconds = time.perf_counter() - started

    return TrainingResult(
        scenario=scenario,
        seed=seed,
        epochs=epochs,
        parameters=parameters,
        seconds=seconds,
        history=history,
        train=evaluate(model, train_loader, index_to_label),
        val=evaluate(model, val_loader, index_to_label),
        test=evaluate(model, test_loader, index_to_label),
        label_to_index=mapping,
    )
