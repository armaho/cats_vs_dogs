"""
Training settings shared by both parts of the project.
Both notebooks import them from here.
Choose them by comparing runs on the validation set.
"""
import torch

# Initial settings for a short validation trial.
BATCH_SIZE = 32
NUM_EPOCHS = 5


def make_optimizer(model):
    """Return the optimizer for model.parameters()"""
    return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)


def make_scheduler(optimizer):
    """Return a learning-rate scheduler (stepped once per epoch), or None."""
    return None
