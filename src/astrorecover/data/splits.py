"""Utilities for deterministic dataset splitting at source-image level."""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np


def split_indices(n_items: int, train: float = 0.8, validation: float = 0.1,
                  seed: int = 42) -> dict[str, list[int]]:
    """Split item indices reproducibly. Split source images before generating crops."""
    if n_items < 1:
        raise ValueError("n_items must be at least 1")
    if train <= 0 or validation < 0 or train + validation >= 1:
        raise ValueError("Require train > 0, validation >= 0, and train + validation < 1")
    indices = np.random.default_rng(seed).permutation(n_items).tolist()
    n_train = max(1, int(n_items * train))
    n_val = int(n_items * validation)
    if n_train + n_val >= n_items:
        n_val = max(0, n_items - n_train - 1)
    return {
        "train": indices[:n_train],
        "validation": indices[n_train:n_train + n_val],
        "test": indices[n_train + n_val:],
    }
