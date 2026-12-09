import torch.nn as nn


def conv_block(in_channels, out_channels, kernel_size, num_convs=1):
    """
    One encoder block: num_convs times (Conv -> BatchNorm -> ReLU), then a 2x2 MaxPool.
    Return an nn.Sequential whose last layer is the MaxPool.

    You may add arguments (e.g. padding) if your design needs them.
    """
    # TODO
    raise NotImplementedError("TODO: complete this part")


class ClassifierCNN(nn.Module):
    """
    CNN for Cat/Dog classification of 3x224x224 images.

    Required structure (the multitask model in multitask_models.py relies on it):
      self.features:   nn.Sequential of conv_block(...) blocks
      self.classifier: nn.Sequential starting with nn.Flatten()
    """

    def __init__(self, num_classes=2):
        super().__init__()

        # TODO: define self.features and self.classifier.
        raise NotImplementedError("TODO: complete this part")

    def forward(self, x):
        # TODO: features -> classifier; return the class logits [B, num_classes].
        raise NotImplementedError("TODO: complete this part")
