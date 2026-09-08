
"""
Metadata Generator

Creates a unified dataset_metadata.json file by aggregating:
- ingestion log, preprocessing log, split log if exist
- simple dataset statistics
- normalization stats

This class is intended to run AFTER dataset is already split into train, val, test subfolders.
"""

from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
from PIL import Image

from omegaconf import DictConfig

from src.utils.json_handler import write_json, read_json

import logging

logger = logging.getLogger(__name__)

class MetadataGenerator:
    """
    Aggregates logs and dataset statistics into a unified metadata file.

    It reads structured log files from the pipeline and produces
    dataset_metadata.json with:
    - dataset name and version
    - preprocessing summary
    - split summary (ratios and counts)
    - image/mask properties
    - normalization statistics (computed on the training split)
    - annotation format description
    - any warnings from previous stages

    Typical usage:
        generator = MetadataGenerator(cfg)
        generator.run()
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.dataset_root = Path(cfg.paths.datasets_processed) / cfg.dataset.name
        self.logs_dir = self.dataset_root / "logs"

    # ---------------------------------------------------------------------
    # HELPER METHODS FOR READING LOG FILES
    # ---------------------------------------------------------------------
    def _load_log(self, filename: str) -> Optional[Dict[str, Any]]:
        """Helper to safely load a JSON log file from the logs/ directory."""
        path = self.logs_dir / filename
        if not path.exists():
            logger.warning(f"Log not found: {path}")
            return None
        logger.info(f"Loaded log: {path}")
        return read_json(path)

    # ---------------------------------------------------------------------
    # BASIC METADATA EXTRACTION
    # ---------------------------------------------------------------------
    @staticmethod
    def _extract_preprocessing_summary(pre_log: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract a minimal, reusable summary of preprocessing parameters.

        :param pre_log: Loaded preprocessing_log.json dictionary.
        :returns: Dict summarizing preprocessing configuration.
        """
        if not pre_log:
            return {}

        return {
            "resize": pre_log.get("preprocessing_config", {}).get("resize", {}),
            "masks": pre_log.get("preprocessing_config", {}).get("masks", {}),
            "normalization_requested": pre_log.get("preprocessing_config", {}).get("normalization", {}),
            "num_samples_processed": pre_log.get("num_samples", None),
        }

    @staticmethod
    def _extract_split_summary(split_log: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract split ratios and file allocations.

        :param split_log: Loaded split_log.json dictionary.
        :returns: Dict summarizing split details.
        """
        if not split_log:
            return {}

        splits = split_log.get("splits", {})
        return {
            "ratios": split_log.get("ratio"),
            "counts": {split: len(ids) for split, ids in splits.items()},
            "splits": splits,
        }

    # ---------------------------------------------------------------------
    # DATASET SCANNING & STATISTICS
    # ---------------------------------------------------------------------
    @staticmethod
    def _compute_split_pixel_stats(folder: Path) -> Dict[str, Any]:
        """
        Computes mean and std for all images inside a split folder.

        -Computes stats across all pixels in all images

        :param folder: Path to e.g. dataset/train
        :returns: Dict with mean and std per channel.
        """
        logger.info(f" Computing normalization statistics {folder}")
        images_dir = folder / "images"
        if not images_dir.exists():
            return {}

        means = []
        stds = []

        for img_path in images_dir.glob("*.png"):
            img = np.array(Image.open(img_path)).astype(np.float32) / 255.0
            means.append(img.mean(axis=(0, 1)))
            stds.append(img.std(axis=(0, 1)))

        if not means:
            return {}

        return {
            "mean": np.mean(means, axis=0).tolist(),
            "std": np.mean(stds, axis=0).tolist(),
        }

    # ---------------------------------------------------------------------
    # BUILD FINAL METADATA STRUCTURE
    # ---------------------------------------------------------------------
    def _build_metadata(
        self,
        setup_log: Dict[str, Any] | None,
        pre_log: Dict[str, Any] | None,
        split_log: Dict[str, Any] | None,
        train_norm_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Builds the final dataset metadata dictionary.

        :param setup_log: Ingestion metadata (logs/ingestion_log.json)
        :param pre_log: Preprocessing metadata (logs/preprocessing_log.json)
        :param split_log: Split metadata (logs/split_log.json)
        :param train_norm_stats: Pixel normalization stats for train split.
        :returns: Dictionary ready to write to dataset_metadata.json.
        """
        logger.info("Building dataset metadata")
        preprocessing_summary = self._extract_preprocessing_summary(pre_log)
        split_summary = self._extract_split_summary(split_log)

        metadata = {
            "dataset": self.cfg.dataset.name,
            # "dataset_version": self.cfg.dataset.version,
            "timestamp": datetime.now().isoformat(),

            # High-level summary
            "description": f"Processed dataset for {self.cfg.dataset.name}",

            # Logs for tracing the pipeline
            "dataset_setupt": setup_log or {},
            "preprocessing": preprocessing_summary,
            "splits": split_summary,

            # Image properties (inferred from preprocessing)
            "image_properties": {
                "width": preprocessing_summary.get("resize", {}).get("target_size", [None, None])[0],
                "height": preprocessing_summary.get("resize", {}).get("target_size", [None, None])[1],
                "channels": 3,
                "color_space": "RGB",
                "pixel_range": "0-255",
            },

            # Mask annotation format
            "annotation_format": {
                "mask_type": "binary",
                "foreground_value": 255,
                "background_value": 0,
                "file_type": "png",
            },

            # Pixel normalization (computed only on train)
            "normalization": train_norm_stats,

            # Structural info for loading
            "structure": {
                "train": str(self.dataset_root / "train"),
                "val": str(self.dataset_root / "val"),
                "test": str(self.dataset_root / "test"),
                "images_folder_name": "images",
                "masks_folder_name": "masks",
            },
        }

        return metadata

    # ---------------------------------------------------------------------
    # MAIN ENTRY POINT
    # ---------------------------------------------------------------------
    def run(self) -> None:
        """
        Main execution method.
        Loads logs, extracts metadata, computes basic dataset statistics,
        and writes dataset_metadata.json.
        """
        logger.info("Generating dataset metadata")

        # Load logs
        setup_log = self._load_log("dataset_setup_log.json")
        pre_log = self._load_log("preprocessing_log.json")
        split_log = self._load_log("split_log.json")

        # Normalization stats
        train_dir = self.dataset_root / "train"
        train_norm_stats = self._compute_split_pixel_stats(train_dir)

        # Build aggregated metadata
        metadata = self._build_metadata(
            setup_log=setup_log,
            pre_log=pre_log,
            split_log=split_log,
            train_norm_stats=train_norm_stats,
        )

        # 4. Write output
        out_file = self.dataset_root / "metadata.json"
        logger.info(f"Writing metadata to {out_file}")
        write_json(out_file, metadata)

        logger.info("Metadata generation complete")
