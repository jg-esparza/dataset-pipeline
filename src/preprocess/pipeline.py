from pathlib import Path
import cv2

from omegaconf import DictConfig

from .masks import load_masks, handle_multiple_masks, create_zero_mask, clip_mask

from .resize import resize_image
from .normalization import normalize_image


def preprocess_sample(
    image_path: Path,
    mask_paths: list[Path],
    cfg: DictConfig
):
    """
    Complete preprocessing pipeline for a single image/mask pair.

    :param image_path: Path of a single image.
    :param mask_paths: List of masks paths corresponding to each image.
    :param cfg: Configuration object containing preprocessing parameters.
    :return: Processed image and mask.
    """

    # Load image
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    # --- Mask handling ---
    masks = load_masks(mask_paths)

    if len(masks) == 0:
        # Missing mask
        if cfg.masks.create_if_missing:
            mask = create_zero_mask(img.shape)
        else:
            raise FileNotFoundError(f"No masks found for: {image_path}")
    elif len(masks) == 1:
        mask = masks[0]
    else:
        mask = handle_multiple_masks(masks, strategy=cfg.masks.merge_strategy)

    # --- Resize ---
    if cfg.resize.enabled:
        img = resize_image(
            img,
            size=tuple(cfg.resize.target_size),
            keep_aspect=cfg.resize.keep_aspect_ratio
        )

        mask = resize_image(
            mask,
            size=tuple(cfg.resize.target_size),
            keep_aspect=cfg.resize.keep_aspect_ratio
        )

    return img, mask
