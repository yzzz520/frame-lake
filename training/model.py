"""A small CNN trained from scratch.

Why not ``torchvision.models.resnet18``: ResNet-18 is 11.2 M parameters and, without
pretrained weights, converges slowly on ~800 synthetic images — it would make each
arm slow without making the comparison any more meaningful. This network is ~0.3 M
parameters, trains from scratch in seconds per epoch on CPU, and has the same
structural ingredients (conv + BN + ReLU + global average pooling), so the
data-quality effect is what the experiment measures.

No pretrained weights anywhere: the experiment must be reproducible offline, and a
pretrained backbone would carry visual priors that partly mask dirty training data.
"""

from __future__ import annotations

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """32 → 64 → 128 channel stack, global average pooling, linear head."""

    def __init__(self, num_classes: int, width: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.features = nn.Sequential(
            conv_block(3, width),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 4),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != 3:
            raise ValueError(f"expected NCHW RGB input, got {tuple(inputs.shape)}")
        return self.classifier(self.pool(self.features(inputs)))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )


def build_model(num_classes: int, width: int = 32, seed: int = 0) -> SmallCNN:
    """Construct the model and initialise it deterministically for ``seed``."""
    torch.manual_seed(seed)
    model = SmallCNN(num_classes=num_classes, width=width)
    return model
