from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

import cv2
from omegaconf import DictConfig
from tqdm import tqdm

from .pipeline import preprocess_sample
from src.utils.io import is_file, move_file, remove_directory
from src.utils.json_handler import write_json

import logging

logger = logging.getLogger(__name__)

class Preprocessing:
    """
    Orchestrates the full preprocessing pipeline:
      - Match images with masks
      - Run preprocess_sample()
      - Save processed samples
      - Generate metadata (per-sample and dataset-wide)

    Usage:
    import PreprocessingRunner

    preprocessing_runner = PreprocessingRunner(cfg)
    preprocessing_runner.run()
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

        self.raw_root = Path(cfg.paths.datasets_raw) / cfg.dataset.name
        self.processed_root = Path(cfg.paths.datasets_processed) / cfg.dataset.name

        self.images_raw = self.raw_root / "images"
        self.masks_raw = self.raw_root / "masks"

        self.processed_images = self.processed_root / "images"
        self.processed_masks = self.processed_root / "masks"
        self.log_dir = self.processed_root / "logs"

    # -------------------------------------------------------------------------
    # UTILITY HELPERS
    # -------------------------------------------------------------------------

    def _collect_image_mask_pairs(self) -> Dict[str, Dict[str, Any]]:
        """
        Create mapping from image filename → {image_path, mask_paths}

        :return: Dictionary with images and their corresponding masks.
        """
        logger.debug("Collecting image mask pairs")
        mapping = {}

        for img_path in self.images_raw.iterdir():
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue

            base = img_path.stem
            mask_candidates = list(self.masks_raw.glob(f"{base}*"))

            mask_paths = [m for m in mask_candidates if is_file(m)]

            mapping[base] = {
                "image_path": img_path,
                "mask_paths": mask_paths,
            }

        return mapping

    def _create_target_directories(self) -> None:
        """
        Creates directories to store preprocessed images, masks and metadata.

        :return: None.
        """
        logger.debug("Creating directories to store preprocessed files")
        self.processed_images.mkdir(parents=True, exist_ok=True)
        self.processed_masks.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_raw_directory(self) -> None:
        """
        Remove decompressed raw images and masks.

        :return: None.
        """
        logger.info(f"Removing raw dataset from {self.raw_root}")
        remove_directory(self.raw_root)

    def _move_log_files(self) -> None:
        """
        Move dataset setup log file to processed folder.

        :return: None.
        """
        logger.info(f"Moving log files to {self.log_dir}")
        move_file(self.raw_root / "dataset_setup_log.json", self.log_dir / "dataset_setup_log.json")

    # -------------------------------------------------------------------------
    # MAIN LOGIC
    # -------------------------------------------------------------------------

    def run(self):
        """
        Execute preprocessing for all samples.

        :return: None.
        """
        self._create_target_directories()
        mapping = self._collect_image_mask_pairs()
        per_sample_metadata = []
        logger.info(f"Preprocessing for all samples {len(mapping.items())}")
        for idx, (base, record) in tqdm(enumerate(mapping.items())):
            img_path = record["image_path"]
            mask_paths = record["mask_paths"]

            # Run the pipeline
            img_p, mask_p = preprocess_sample(
                image_path=img_path,
                mask_paths=mask_paths,
                cfg=self.cfg.preprocessing,
            )

            # Save processed files
            out_img_path = self.processed_images / f"{base}.png"
            out_mask_path = self.processed_masks / f"{base}.png"

            cv2.imwrite(str(out_img_path), img_p)
            cv2.imwrite(str(out_mask_path), mask_p)

            # Create metadata entry
            per_sample_metadata.append({
                "id": base,
                "input_image": str(img_path),
                "input_masks": [str(p) for p in mask_paths],
                "output_image": str(out_img_path),
                "output_mask": str(out_mask_path),
                "final_shape": img_p.shape[:2],
            })

        # Move ingestion metadata
        self._move_log_files()

        # Dataset-level metadata
        dataset_meta = self._build_dataset_metadata(per_sample_metadata)

        # Save metadata
        self._write_preprocessing_log(dataset_meta)

        if self.cfg.remove_raw_data:
            self._cleanup_raw_directory()

        logger.info("Preprocessing completed")

    # -------------------------------------------------------------------------
    # METADATA HELPERS
    # -------------------------------------------------------------------------

    def _build_dataset_metadata(self, sample_metadata: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Construct a metadata dictionary containing preprocessing details.

        :param sample_metadata: Per sample metadata including processed image and masks details.
        :return: Dictionary with preprocessing details.
        """
        return {
            "dataset": str(self.cfg.dataset.name),
            "timestamp": datetime.now().isoformat(),
            "num_samples": len(sample_metadata),
            "preprocessing_config": {
                "resize": {
                    "enabled": bool(self.cfg.preprocessing.resize.enabled),
                    "target_size": tuple(self.cfg.preprocessing.resize.target_size) if self.cfg.preprocessing.resize.enabled else None,
                    "keep_aspect_ratio": bool(self.cfg.preprocessing.resize.keep_aspect_ratio) if self.cfg.preprocessing.resize.keep_aspect_ratio else None,
                },
                "masks": {
                        "create_if_missing": bool(self.cfg.preprocessing.masks.create_if_missing),
                        "merge_strategy": str(self.cfg.preprocessing.masks.merge_strategy),
                        "threshold": float(self.cfg.preprocessing.masks.threshold)
                },
            },
            "samples": sample_metadata,
        }

    def _write_preprocessing_log(self, metadata: Dict[str, Any]) -> None:
        """
        Save metadata to preprocessing_log.json.

        :param: metadata: Dictionary with metadata to save.
        :return: None
        """
        out_path = self.log_dir / "preprocessing_log.json"
        write_json(out_path, metadata)
        logger.info(f"Preprocessing log saved in {out_path}")
