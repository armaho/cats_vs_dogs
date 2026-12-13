import torch
import torch.nn as nn
import torch.nn.functional as F

from .classification_models import ClassifierCNN


class ConvBlock(nn.Module):
    """Fuse decoder and skip features while preserving their spatial size."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class MultiTaskCNN(ClassifierCNN):
    """
    ClassifierCNN + UNet segmentation head (two-headed network).

    forward(x) returns (class_logits [B, num_classes], segmentation_logits [B, 1, H, W]).
    """

    def __init__(self, num_classes=2):
        super().__init__(num_classes=num_classes)

        # Use the matching encoder skip width as each decoder block's output width.
        self.decoder = nn.ModuleList([
            ConvBlock(64 + 48, 48),
            ConvBlock(48 + 32, 32),
            ConvBlock(32 + 24, 24),
            ConvBlock(24 + 16, 16),
        ])
        self.mask_head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        image_size = x.shape[-2:]
        skips = []
        for block in self.features[:-1]:
            skip = block[:-1](x)
            skips.append(skip)
            x = block[-1](skip)

        bottleneck = self.features[-1](x)
        class_logits = self.classifier(bottleneck)

        decoded = bottleneck
        for block, skip in zip(self.decoder, reversed(skips)):
            decoded = F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            decoded = block(torch.cat((decoded, skip), dim=1))

        if decoded.shape[-2:] != image_size:
            decoded = F.interpolate(decoded, size=image_size, mode="bilinear", align_corners=False)
        return class_logits, self.mask_head(decoded)
