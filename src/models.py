"""Model architectures: ScratchCNN baseline and pretrained EfficientNet-B0."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

from src.config import NUM_CLASSES


class ScratchCNN(nn.Module):
    """Compact 4-block CNN trained from scratch as the baseline model."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4) -> None:
        super().__init__()
        self.block1 = self._conv_block(3, 32)
        self.block2 = self._conv_block(32, 64)
        self.block3 = self._conv_block(64, 128)
        self.block4 = self._conv_block(128, 256)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.75),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.classifier(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional layer for Grad-CAM."""
        return self.block4[0]


def build_efficientnet_b0(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Load EfficientNet-B0 with ImageNet weights and a custom 4-class head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_efficientnet_top_blocks(model: nn.Module, num_blocks: int = 3) -> None:
    """Unfreeze the last `num_blocks` feature blocks of EfficientNet-B0 for fine-tuning."""
    feature_blocks = list(model.features.children())
    for block in feature_blocks[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Factory function for supported architectures."""
    if model_name == "scratch_cnn":
        return ScratchCNN(num_classes=num_classes)
    if model_name == "efficientnet_b0":
        return build_efficientnet_b0(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(
        f"Unknown model '{model_name}'. Expected 'scratch_cnn' or 'efficientnet_b0'."
    )


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the convolutional layer to hook for Grad-CAM."""
    if model_name == "scratch_cnn":
        if isinstance(model, ScratchCNN):
            return model.get_gradcam_target_layer()
        return model.block4[0]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported model_name for Grad-CAM: {model_name}")
