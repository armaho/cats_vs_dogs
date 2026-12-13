import torch.nn as nn


def conv_block(in_channels, out_channels, kernel_size, num_convs=1, padding=0):
    """Build one or two Conv-BatchNorm-ReLU stages followed by 2x2 max pooling."""
    if num_convs not in (1, 2):
        raise ValueError("An encoder block must have one or two convolutions.")

    layers = []
    for _ in range(num_convs):
        layers.extend([
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        ])
        in_channels = out_channels

    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class ClassifierCNN(nn.Module):
    """Classify 3x224x224 RGB images and return raw class logits."""

    def __init__(self, num_classes=2):
        super().__init__()

        # Part 2 uses the layers before each block's final pool for its skip connections.
        self.features = nn.Sequential(
            conv_block(3, 16, kernel_size=3, padding=1),
            conv_block(16, 24, kernel_size=3, padding=1),
            conv_block(24, 32, kernel_size=3, num_convs=2, padding=1),
            conv_block(32, 48, kernel_size=3, num_convs=2, padding=1),
            conv_block(48, 64, kernel_size=3, num_convs=2, padding=1),
        )

        # Five pools take a 224x224 input down to 7x7.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features)
