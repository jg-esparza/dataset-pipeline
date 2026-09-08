"""
This module standardizes dataset directories into a canonical structure:
    root/images/
    root/masks/
"""
import os
from pathlib import Path
from typing import List, Dict, Any

import warnings

from src.utils.io import directory_exists, ensure_class_directories, file_is_mask, copy_file

import logging

logger = logging.getLogger(__name__)

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}

def folder_already_structured(root: Path) -> bool:
    """
    Return True if the dataset is already structured into `images/` and `masks/` dirs.

    :param root: Root directory of the dataset.
    :return: True if the dataset is already structured into `images/` and `masks/` dirs, False otherwise.
    """
    return directory_exists(root / "images") and directory_exists(root / "masks")

def clean_file_name(filename: str) -> str:
    """
    Remove spaces and unwanted chars from filenames to ensure consistency.

    :param filename: Filename to clean.
    :return: Cleaned filename.
    """
    return filename.replace(" ", "")

def dataset_summary(root, summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Update summary with final counts.

    :param root: Root directory of the dataset.
    :param summary: Dictionary with final counts.
    :return: Dictionary with final counts.
    """
    summary["image_count"] = len(os.listdir(root/"images"))
    summary["mask_count"] = len(os.listdir(root/"masks"))
    return summary

def structure_folder(root: Path, classes: List[str]) -> Dict[str, Any]:
    """
    Standardize dataset folder structure into images/ and masks/.

    Extracts files from class-based subfolders (e.g. BUSI) and moves them into:
        root/images/
        root/masks/

    Notes:
    - Only reorganizes files.
    - Integrity checks warn about unmatched image/mask pairs.

    :param root: Root directory of the dataset.
    :param classes: List of classes.
    :return: Dictionary with data ingestion summary.
    """
    logger.info(f"Structure dataset in {root}")
    summary = {
        "classes_processed": [],
        "warnings": []
    }
    if folder_already_structured(root):
        dataset_summary(root, summary)
        return summary
    ensure_class_directories(root, classes)
    # Create directories
    images_dir = root / "images"
    masks_dir = root / "masks"

    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0
    mask_count = 0

    # iterate class folders
    for cls in classes:
        summary["classes_processed"].append(cls)
        class_dir = root / cls
        logger.debug(f"Moving files from class {cls} to masks folder")
        for file in class_dir.iterdir():
            if file.suffix.lower() not in VALID_IMAGE_SUFFIXES:
                continue  # skip non-images

            cleaned_name = clean_file_name(file.name)

            if file_is_mask(file):
                mask_count += 1
                # copy mask → masks/
                copy_file(file, masks_dir / cleaned_name)
            else:
                image_count += 1
                # copy image → images/
                copy_file(file, images_dir / cleaned_name)

    # Integrity check
    if image_count != mask_count:
        logger.warning(
            f"Integrity warning: number of images ({image_count}) "
            f"!= number of masks ({mask_count}). "
            )
        summary["warnings"].append(f"Mismatch: {image_count} images vs {mask_count} masks")
    return dataset_summary(root, summary)
