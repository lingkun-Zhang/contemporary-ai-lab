"""Models trained from scratch on RGB 32 x 32 CIFAR images.

TinyCNN is the lab's compact six-convolution baseline. The residual architecture
follows He et al., https://arxiv.org/abs/1512.03385, using a CIFAR input stem
(3 x 3 / stride 1, no initial max-pool), as in the reference implementation at
https://github.com/kuangliu/pytorch-cifar/blob/master/models/resnet.py.
Squeeze-and-excitation follows Hu et al., https://arxiv.org/abs/1709.01507:
global pooling -> channel bottleneck -> sigmoid channel gates. An SE block is
placed on the residual branch after its second BatchNorm, before the addition.
All implementations here are self-contained and download no pretrained weights.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def _check_num_classes(num_classes: int) -> None:
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError("num_classes must be an integer.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")


def _check_input(x: Tensor) -> None:
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or x.shape[0] < 1:
        raise ValueError(
            "Expected a nonempty image batch shaped [N, 3, 32, 32], "
            f"received {tuple(x.shape)}."
        )
    if not x.is_floating_point():
        raise TypeError("Images must be floating point tensors after preprocessing.")


def _initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _conv_stage(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=False),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=False),
    )


class TinyCNN(nn.Module):
    """Six 3 x 3 convolutions, three pools, global pooling, and a classifier.

    Dropout is fixed at 0.2 for the architecture baseline; it is not silently
    varied between experiments. ``stage3`` exposes an 8 x 8 map for Grad-CAM.
    The returned values are logits, with no softmax before CrossEntropyLoss.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        _check_num_classes(num_classes)
        self.model_name = "tinycnn"
        self.model_config: dict[str, Any] = {
            "name": self.model_name,
            "channels": [32, 64, 128],
            "convolutions_per_stage": 2,
            "batch_norm": True,
            "dropout": 0.2,
            "num_classes": num_classes,
            "pretrained": False,
        }
        self.stage1 = _conv_stage(3, 32)
        self.stage2 = _conv_stage(32, 64)
        self.stage3 = _conv_stage(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, num_classes)
        self.apply(_initialize)

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x)
        x = self.pool(self.stage1(x))
        x = self.pool(self.stage2(x))
        x = self.pool(self.stage3(x))
        x = self.global_pool(x).flatten(1)
        return self.classifier(self.dropout(x))


class SEBlock(nn.Module):
    """Channel attention with a reduction factor of 16 by default."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels and reduction must be positive.")
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.relu = nn.ReLU(inplace=False)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        gates = self.sigmoid(self.fc2(self.relu(self.fc1(self.pool(x)))))
        return x * gates


class BasicBlock(nn.Module):
    """Two convolutions and a residual connection, with optional SE."""

    expansion = 1

    def __init__(
        self, in_channels: int, channels: int, stride: int = 1, use_se: bool = False
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, reduction=16) if use_se else nn.Identity()
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        self.relu2 = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu2(out + residual)


class CifarResNet(nn.Module):
    """ResNet18 layout adapted to CIFAR resolution, optionally with SE gates.

    This is the common CIFAR-adapted ResNet18 (four stages, [2, 2, 2, 2]),
    not the separate original-paper CIFAR ResNet20/32/56 family.
    """

    def __init__(self, num_classes: int = 10, use_se: bool = False) -> None:
        super().__init__()
        _check_num_classes(num_classes)
        self.model_name = "se_resnet18" if use_se else "resnet18"
        self.model_config: dict[str, Any] = {
            "name": self.model_name,
            "stage_widths": [64, 128, 256, 512],
            "blocks_per_stage": [2, 2, 2, 2],
            "stem_kernel": 3,
            "stem_stride": 1,
            "initial_max_pool": False,
            "se_reduction": 16 if use_se else None,
            "num_classes": num_classes,
            "pretrained": False,
        }
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)
        self.layer1 = self._make_stage(64, 64, stride=1, use_se=use_se)
        self.layer2 = self._make_stage(64, 128, stride=2, use_se=use_se)
        self.layer3 = self._make_stage(128, 256, stride=2, use_se=use_se)
        self.layer4 = self._make_stage(256, 512, stride=2, use_se=use_se)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)
        self.apply(_initialize)

    @staticmethod
    def _make_stage(
        in_channels: int, channels: int, stride: int, use_se: bool
    ) -> nn.Sequential:
        return nn.Sequential(
            BasicBlock(in_channels, channels, stride=stride, use_se=use_se),
            BasicBlock(channels, channels, stride=1, use_se=use_se),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    """Create a model without downloading or using any pretrained weights."""
    if not isinstance(name, str):
        raise TypeError("Model name must be a string.")
    _check_num_classes(num_classes)
    name = name.strip().lower()
    if name == "tinycnn":
        return TinyCNN(num_classes=num_classes)
    if name == "resnet18":
        return CifarResNet(num_classes=num_classes, use_se=False)
    if name == "se_resnet18":
        return CifarResNet(num_classes=num_classes, use_se=True)
    raise ValueError(
        f"Unknown model {name!r}; choose tinycnn, resnet18, or se_resnet18."
    )


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return an 8 x 8 target feature layer for the lab's Grad-CAM analysis.

    An intermediate residual stage is used instead of the 4 x 4 last stage to
    retain somewhat more spatial detail. This choice must be recorded in the
    analysis; the heatmap is still a coarse explanation, not object detection.
    """
    if isinstance(model, TinyCNN):
        return model.stage3
    if isinstance(model, CifarResNet):
        return model.layer3[-1]
    raise TypeError("Grad-CAM target selection supports only models built by this lab.")


def count_parameters(model: nn.Module) -> int:
    """Count all parameters, including any that have been frozen by the caller."""
    return sum(parameter.numel() for parameter in model.parameters())
