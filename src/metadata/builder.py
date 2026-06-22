
import os
import cv2
import numpy as np
from pathlib import Path
from .schema import DatasetMetadata, SampleMetadata, PreprocessingConfig


def compute_pixel_stats(img):
    return {
        "mean": float(np.mean(img)),
        "std": float(np.std(img)),
        "min": float(np.min(img)),
        "max": float(np.max(img)),
    }


def compute_mask_stats(mask):
    # percentage of foreground pixels
    if mask is None:
        return None
    fg = np.sum(mask > 0)
    total = mask.size
    return {"area_percentage": float(fg / total)}


def build_sample_metadata(
    sample_id,
    img_path,
    mask_path,
    split,
):
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    h, w = img.shape[:2]

    pixel_stats = compute_pixel_stats(img)

    mask_stats = None
    if mask_path:
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        mask_stats = compute_mask_stats(mask)

    return SampleMetadata(
        id=sample_id,
        image_path=str(img_path),
        mask_path=str(mask_path) if mask_path else None,
        split=split,
        width=w,
        height=h,
        pixel_stats=pixel_stats,
        mask_stats=mask_stats,
    )


def build_dataset_metadata(
    dataset_name,
    source_info,
    modality,
    task_type,
    class_info,
    splits_config,
    preprocessing_cfg,
    sample_metadata_list,
):
    preprocessing = PreprocessingConfig(
        image_size=preprocessing_cfg["target_size"],
        normalization=preprocessing_cfg["normalization"]["method"],
        augmentations_used=list(
            preprocessing_cfg.get("augmentations", {}).keys()
        ),
    )

    dmeta = DatasetMetadata(
        dataset_name=dataset_name,
        source=source_info,
        modality=modality,
        task_type=task_type,
        num_samples=len(sample_metadata_list),
        preprocessing=preprocessing,
        splits={
            "train": splits_config["train_ratio"],
            "val": splits_config["val_ratio"],
            "test": 1 - splits_config["train_ratio"] - splits_config["val_ratio"],
        },
        classes=class_info,
        instances=sample_metadata_list,
    )

    return dmeta
