"""Sample lists and the PyTorch dataset.

The sample list is the same JSONL shape the Spark jobs consume (one object per
line, produced from the frozen manifest plus the frame index), reduced to the
fields a classifier needs::

    {"frame_id": 12, "path": "var/train/corpus/img_00012.png",
     "label": "pano", "split": "train", "quality_gate": "pass", "bucket": "A"}

Keeping it a plain file has two benefits: the two experiment arms are two files
that can be diffed, and a training run can be reproduced from a manifest without
the platform database.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True, slots=True)
class Sample:
    frame_id: int
    path: str
    label: str
    split: str
    quality_gate: str = "pass"
    bucket: str = "B"

    def as_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "path": self.path,
            "label": self.label,
            "split": self.split,
            "quality_gate": self.quality_gate,
            "bucket": self.bucket,
        }


def write_samples(path: str | Path, samples: Sequence[Sample]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.as_dict(), ensure_ascii=False) + "\n")
    return len(samples)


def read_samples(path: str | Path) -> list[Sample]:
    rows: list[Sample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        rows.append(
            Sample(
                frame_id=int(payload["frame_id"]),
                path=str(payload["path"]),
                label=str(payload["label"]),
                split=str(payload["split"]),
                quality_gate=str(payload.get("quality_gate", "pass")),
                bucket=str(payload.get("bucket", "B")),
            )
        )
    return rows


def build_transforms(image_size: int, train: bool):
    """Augmentation for training, resize+normalise for evaluation.

    Augmentation is deliberately weak (horizontal flip + small random crop): this
    experiment measures *data quality*, so any strong augmentation would blur the
    difference between the two arms.
    """
    # Grayscale is applied in both arms: the generator's classes differ in palette
    # *and* texture scale, and colour alone makes the task trivially separable
    # (measured: every seed hit ~95 % test accuracy in one epoch, i.e. no headroom
    # for the data-quality effect to show). Grayscale forces the model onto texture
    # and structure, which is the harder, more realistic version of the task.
    if train:
        return transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop(image_size, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FrameDataset(Dataset):
    """Decodes one image per item; label comes from the sample list."""

    def __init__(
        self,
        samples: Sequence[Sample],
        label_to_index: dict[str, int],
        image_size: int = 96,
        train: bool = False,
    ) -> None:
        if not samples:
            raise ValueError("dataset is empty")
        missing = {s.label for s in samples} - set(label_to_index)
        if missing:
            raise KeyError(f"labels not in the class map: {sorted(missing)}")
        self.samples = list(samples)
        self.label_to_index = dict(label_to_index)
        self.image_size = int(image_size)
        self.transform = build_transforms(self.image_size, train=train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        sample = self.samples[index]
        try:
            with Image.open(sample.path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception:
            # A corrupt file must not abort a run: return a black frame so the
            # sample still occupies its slot and shows up in the metrics.
            tensor = torch.zeros(3, self.image_size, self.image_size)
        return tensor, self.label_to_index[sample.label], sample.frame_id


def label_map(samples: Sequence[Sample]) -> dict[str, int]:
    """Sorted, stable label → index mapping (identical across arms and seeds)."""
    labels = sorted({sample.label for sample in samples})
    return {label: index for index, label in enumerate(labels)}


def class_counts(samples: Sequence[Sample], mapping: dict[str, int]) -> dict[str, int]:
    counts = {label: 0 for label in mapping}
    for sample in samples:
        counts[sample.label] += 1
    return counts


def describe(samples: Sequence[Sample]) -> dict[str, object]:
    labels = [sample.label for sample in samples]
    unique, counts = np.unique(np.asarray(labels), return_counts=True)
    return {
        "items": len(samples),
        "classes": {str(k): int(v) for k, v in zip(unique, counts)},
        "gate_fail": sum(1 for sample in samples if sample.quality_gate != "pass"),
    }
