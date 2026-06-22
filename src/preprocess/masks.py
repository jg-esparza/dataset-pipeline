"""
Mask preprocessing utilities:
 - ensure mask path exists
 - load multiple masks
 - merge or select masks according to config
 - create zero masks
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List


def load_masks(mask_paths: List[Path]) -> List[np.ndarray]:
    """
    Load mask files from disk.

    :param mask_paths: List of mask paths.
    :return: List of loaded masks as arrays.
    """
    masks = []
    for p in mask_paths:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            masks.append(m)
    return masks


def handle_multiple_masks(masks: List[np.ndarray], strategy: str = "sum") -> np.ndarray:
    """
    Handle with multiple masks to generate a mask per file.

    Sum multiple masks into a unique array or take the first mask found as unique mask or sum masks.

    :param masks: List of masks.
    :param strategy: Strategy to use for mask generation.
    :return: Unique mask.
    """
    if strategy == "first":
        return masks[0].copy()
    elif strategy == "sum":
        merged = np.sum(masks, axis=0)
        return merged.astype("uint8")
    else:
        raise ValueError(f"Unknown merge strategy: {strategy}")


def create_zero_mask(shape: tuple) -> np.ndarray:
    """
    Create a zero-valued mask for missing mask cases.

    :param shape: Shape of the mask (H, W).
    :return: Zero-valued mask.
    """
    return np.zeros(shape[:2], dtype="uint8")

def clip_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Clip the given mask according to a threshold.

    :param mask: Mask to be clipped.
    :param threshold: Threshold.
    :return: Clipped mask.
    """
    if mask.max() > 1:
        mask = mask / 255
    mask = np.where(mask > threshold, 1, 0)
    return mask.astype("uint8")
