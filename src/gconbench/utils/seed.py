"""Deterministic seeding across torch, numpy, random, cuda."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_all_seeds(seed: int, *, deterministic_cuda: bool = True) -> None:
    """Seed every RNG that affects gconbench computations.

    ``deterministic_cuda=True`` trades speed for reproducibility on CUDA. Set
    ``False`` for production training runs where you have explicitly accepted
    nondeterminism for throughput.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
