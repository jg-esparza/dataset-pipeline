"""
Folder structure normalization utilities.

This module standardizes dataset directories into a canonical structure:
    root/images/
    root/masks/

No pixel-level transformation happens here.
"""


import os
from pathlib import Path
from typing import List, Dict, Any

import shutil
import warnings

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}

def directory_not_exists(root: Path) -> bool:
    """
    Check whether the directory does not exist.

    Parameters:
        root (Path): Root directory of the dataset.
    Returns:
        bool: True if the directory does not exist, False otherwise.
    """
    p = Path(root)
    return not p.exists()

def folder_already_structured(root: Path) -> bool:
    """
    Return True if the dataset is already structured into `images/` and `masks/` dirs.

    Parameters:
        root (Path): Root directory of the dataset.

    Returns:
        bool: True if the dataset is already structured into `images/` and `masks/` dirs, False otherwise.
    """
    # direct folders
    # images = list(root.rglob("images"))
    # masks = list(root.rglob("masks"))
    return (root / "images").exists() and (root / "masks").exists()

def ensure_class_directories(root: Path, classes: List[str]) -> None:
    """
    Ensure that expected class subdirectories exist.

    Parameters:
        root (Path): Root directory of the dataset.
        classes (List[str]): List of classes.

    Returns:
        None
    """
    for cls in classes:
        class_dir = root / cls
        if not class_dir.exists():
            raise NotADirectoryError(class_dir)


def rename_directory(root: Path, target: Path) -> None:
    """
    Rename dataset directory.

    Parameters:
        root (Path): Root directory of the dataset.
        target (Path): Target directory.

    Returns:
        None
    """
    os.rename(root, target)

def clean_nonstandard_directories(root: Path) -> None:
    """
    Remove non-standard folders after successful structuring.
    Keeps:
        - images/
        - masks/
        - ingestion_log.json (or any .json metadata files)

    Parameters:
        root (Path): Root directory of the dataset.

    Returns:
        None
    """
    for entry in root.iterdir():
        if entry.name in {"images", "masks"}:
            continue
        if entry.suffix == ".json":
            continue
        shutil.rmtree(entry)

def clean_file_name(filename: str) -> str:
    """
    Remove spaces and unwanted chars from filenames to ensure consistency.

    Parameters:
        filename (str): Filename to clean.

    Returns:
        str: Cleaned filename.
    """
    return filename.replace(" ", "")

def is_mask_file(path: Path) -> bool:
    """
    Heuristic to detect mask files by name.

    Parameters:
        path (Path): Path to the mask files.

    Returns
        bool: True if the 'mask' in name, False otherwise.
    """
    name = path.name.lower()
    return "mask" in name or name.endswith("_mask.png")

def dataset_summary(root, summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Update summary with final counts.

    Parameters:
        root (Path): Root directory of the dataset.
        summary (Dict[str, Any]): Dictionary with dataset ingestion summary.

    Returns:
        Dict[str, Any]: Dictionary with final counts.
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

    Parameters:
          root (Path): Directory of the dataset.
          classes (List[str]): List of classes.

    Returns:
          None
    """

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
        print(f"=== Processing class: {cls} ===")
        for file in class_dir.iterdir():
            if file.suffix.lower() not in VALID_IMAGE_SUFFIXES:
                continue  # skip non-images

            cleaned_name = clean_file_name(file.name)

            if is_mask_file(file):
                mask_count += 1
                # copy mask → masks/
                shutil.copy(file, masks_dir / cleaned_name)
            else:
                image_count += 1
                # copy image → images/
                shutil.copy(file, images_dir / cleaned_name)

    # Integrity check
    if image_count != mask_count:
        warnings.warn(
            f"Integrity warning: number of images ({image_count}) "
            f"!= number of masks ({mask_count}). "
            )
        summary["warnings"].append(f"Mismatch: {image_count} images vs {mask_count} masks")
    clean_nonstandard_directories(root)
    return dataset_summary(root, summary)
