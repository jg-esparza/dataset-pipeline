
"""
SplitRunner

Moves processed images/masks into train/val/test folders and
creates split_metadata.json.
"""


from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from omegaconf import DictConfig
from tqdm import tqdm

from .split_utils import split_dataset, validate_split_ratios
from src.utils.io import remove_directory
from src.utils.json_handler import write_json, read_json

import logging

logger = logging.getLogger(__name__)

class Split:
    """
    Run the train/val/test split stage on preprocessed datasets.

    :param cfg: Configuration object containing split parameters.

    Usage:
    split_runner = SplitRunner(cfg)
    split_runner.run()
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

        # Processed dataset root
        self.processed_root = Path(cfg.paths.datasets_processed) / cfg.dataset.name

        # Image and mask directories for processed data
        self.images_dir = self.processed_root / "images"
        self.masks_dir = self.processed_root / "masks"
        # Output directories
        self.split_dirs = {
            "train": self.processed_root / "train",
            "val": self.processed_root / "val",
            "test": self.processed_root / "test",
        }
        # Logs directory
        self.logs_dir = self.processed_root / "logs"

    # -------------------------------------------------------------------------
    # UTILITY HELPERS
    # -------------------------------------------------------------------------

    def _create_target_directories(self):
        """
        Creates train, val, and test subfolders.

        :return: None.
        """
        logger.info("Creating train/ val/ test subfolders")
        for split in self.split_dirs.values():
            (split / "images").mkdir(parents=True, exist_ok=True)
            (split / "masks").mkdir(parents=True, exist_ok=True)

    def _load_stratified_labels(self, items: List[str]) -> List[int]:
        """
        Load stratification labels from preprocessing_log.json.

        :param items: Sample IDs to retrieve labels for.
        :returns: List of labels (ints).
        """

        meta_file = self.logs_dir / "preprocessing_log.json"
        logger.debug(f"Loading stratification labels from {meta_file}")
        if not meta_file.exists():
            raise FileNotFoundError("preprocessing_log.json is required for stratification.")

        meta = read_json(meta_file)

        lookup = {}
        for sample in meta["samples"]:
            mask_path = Path(sample["output_mask"])
            lookup[sample["id"]] = 1 if mask_path.exists() else 0

        return [lookup[i] for i in items]

    def _move_files(self, split_map: Dict[str, List[str]]) -> None:
        """
        Move processed images and masks into train/val/test subfolders.

        :param split_map: Mapping split → list of sample IDs.
        :returns: None.
        """

        for split, ids in split_map.items():
            logger.info(f"Moving processed images and masks into {split} subfolder")
            for sid in tqdm(ids):
                src_img = self.images_dir / f"{sid}.png"
                src_mask = self.masks_dir / f"{sid}.png"

                dst_img = self.split_dirs[split] / "images" / f"{sid}.png"
                dst_mask = self.split_dirs[split] / "masks" / f"{sid}.png"

                src_img.replace(dst_img)
                src_mask.replace(dst_mask)

    def _clean_directory(self) -> None:
        """
        Remove images and masks from subfolders.

        :return: None.
        """
        logger.info(f"Cleaning processed dataset directory")
        remove_directory(self.images_dir)
        remove_directory(self.masks_dir)

    # -------------------------------------------------------------------------
    # METADATA HELPERS
    # -------------------------------------------------------------------------
    def _build_split_metadata(self, split_map: Dict[str, Any], test: float) -> Dict[str, Any]:
        """
        Construct a metadata dictionary containing split details.

        :param split_map: Mapping of sample IDs to splits.
        :return: Dictionary with preprocessing details.
        """
        return {
            "dataset": self.cfg.dataset.name,
            "timestamp": datetime.now().isoformat(),
            "ratio":{
                "train": self.cfg.split.train_ratio,
                "val": self.cfg.split.val_ratio,
                "test": test,
            },
            "splits": split_map,

        }

    def _write_split_info_file(self, split_map: Dict[str, Any], test: float) -> None:
        """
        Save split metadata to split_metadata.json.

        :param split_map: Mapping of sample IDs to splits.
        :returns: None.
        """
        meta = self._build_split_metadata(split_map, test)
        out_file = self.logs_dir / "split_log.json"
        write_json(out_file, meta)
        logger.info(f"Split log saved to {out_file}")

    # -------------------------------------------------------------------------
    # MAIN LOGIC
    # -------------------------------------------------------------------------

    def run(self) -> None:
        """
        Perform dataset splitting, move files, and save split metadata.

        :returns: None.
        """
        self._create_target_directories()

        test = validate_split_ratios(
            self.cfg.split.train_ratio,
            self.cfg.split.val_ratio,
            self.cfg.split.test_ratio,
        )

        items = [p.stem for p in self.images_dir.glob("*.png")]

        # Load labels from preprocessing metadata if stratified=True
        labels = None
        if self.cfg.split.stratified:
            labels = self._load_stratified_labels(items)

        split_map = split_dataset(
            items=items,
            labels=labels,
            train_ratio=float(self.cfg.split.train_ratio),
            val_ratio=float(self.cfg.split.val_ratio),
            seed=self.cfg.split.seed,
            stratified=self.cfg.split.stratified,
        )
        self._move_files(split_map)
        self._write_split_info_file(split_map, test)
        self._clean_directory()
        logger.info("Dataset split completed")