
"""
Train/Val/Test splitting utilities.
"""

import numpy as np
from typing import List, Dict
from sklearn.model_selection import train_test_split

import logging

logger = logging.getLogger(__name__)

def set_global_seed(seed: int) -> None:
    """
    Set NumPy RNG seed for deterministic dataset splitting.

    :param seed: Integer seed for reproducibility.
    :returns: None.
    """
    np.random.seed(seed)


def validate_split_ratios(train: float, val: float, test:float) -> float:
    """
    Validate train/val/test ratios and return test ratio.

    :param train: Training split ratio.
    :param val: Validation split ratio.
    :param test: Test split ratio.
    :returns: Test split ratio.
    """
    if train <= 0 or train >= 1:
        raise ValueError(f"train_ratio must be in (0,1). Got {train}")

    if val < 0 or val >= 1:
        raise ValueError(f"val_ratio must be in [0,1). Got {val}")

    if train + val > 1.0:
        raise ValueError(
            f"train_ratio + val_ratio must be <= 1. "
            f"Got {train+val}"
        )

    if train + val + test != 1.0:
        test = 1 - (train + val)

    # Floating point correction
    if abs((train + val + test) - 1.0) > 1e-6:
        raise ValueError("Ratios do not sum to 1 after correction.")
    logger.info(f"Validated split ratios train:{train:.2f}, val:{val:.2f}, test:{test:.2f}")
    return test

def split_dataset(
    items: List[str],
    labels: List[int] | None,
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
    stratified: bool = False
) -> Dict[str, List[str]]:
    """
    Split a list of item identifiers into train/val/test subsets.

    :param items: List of sample identifiers (e.g., filenames without extension).
    :param labels: Optional list of labels for stratified splitting.
    :param train_ratio: Proportion of samples for training.
    :param val_ratio: Proportion of samples for validation.
    :param seed: Random seed for determinism.
    :param stratified: Whether to use stratified splitting.
    :returns: Dictionary containing 'train', 'val', and 'test' splits.
    """
    set_global_seed(seed)
    items = np.array(items)

    if stratified:
        if labels is None:
            raise ValueError("Labels are required for stratified splitting.")

        train_items, temp_items, train_labels, temp_labels = train_test_split(
            items,
            labels,
            test_size=(1 - train_ratio),
            random_state=seed,
            stratify=labels
        )

        val_ratio_adj = val_ratio / (1 - train_ratio)

        val_items, test_items, _, _ = train_test_split(
            temp_items,
            temp_labels,
            test_size=val_ratio_adj,
            random_state=seed,
            stratify=temp_labels
        )
    else:
        np.random.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_items = items[:n_train]
        val_items = items[n_train: n_train + n_val]
        test_items = items[n_train + n_val:]

    return {
        "train": train_items.tolist(),
        "val": val_items.tolist(),
        "test": test_items.tolist(),
    }
