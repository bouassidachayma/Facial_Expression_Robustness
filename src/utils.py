import random
import numpy as np
import torch

from config import RANDOM_SEED


def set_seed(seed=RANDOM_SEED):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Select GPU when available, otherwise CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


if __name__ == "__main__":
    set_seed()

    device = get_device()

    print("Environment initialized successfully!")
    print("Random seed:", RANDOM_SEED)
    print("Selected device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))