"""
Training settings shared by both parts of the project.
Both notebooks import them from here.
Choose them by comparing runs on the validation set.
"""
import torch

# TODO: choose the batch size and the number of epochs.
BATCH_SIZE = None
NUM_EPOCHS = None


def make_optimizer(model):
    """Return the optimizer for model.parameters()"""
    # TODO
    raise NotImplementedError("TODO: complete this part")


def make_scheduler(optimizer):
    """Return a learning-rate scheduler (stepped once per epoch), or None."""
    # TODO
    raise NotImplementedError("TODO: complete this part")
