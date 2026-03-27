from pathlib import Path
from typing import List, Dict, Any

import json
from datetime import datetime

from omegaconf import DictConfig

from .utils_decompress import decompress
from .folder_structure import structure_folder, directory_not_exists, rename_directory


class Ingestor:
    """
    Coordinates dataset ingestion:
      1. Decompression
      2. Structural normalization (images/ + masks/)
      3. Logging
      4. Renaming to canonical directory


    Notes:
        - Actual pixel-level preprocessing happens later.
        - Download step is intentionally manual due to SSL/Kaggle restrictions.

    """
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        # Datasets directory
        self.datasets_root = Path(cfg.paths.datasets_raw)
        # Dataset
        self.dataset_name = str(cfg.dataset.name)
        self.download_link = str(cfg.dataset.download_link)
        # Folder inside compressed file
        self.input_dir = self.datasets_root / cfg.dataset.directory
        # File target dataset directory
        self.target_dir = self.datasets_root / cfg.dataset.name

    def download(self) -> None:
        """
        Download the dataset into self.input_dir.

        Inform the user that the dataset must be downloaded manually.

        Returns:
            None
        """
        raise NotImplementedError(f"Please download the dataset manually from {self.download_link}\n"
                                  f"Store it in: {self.datasets_root}")

    def decompress(self) -> None:
        """
        Decompress the dataset archive based on config path.

        Returns:
            None
        """
        compressed_file_directory = self.datasets_root / self.cfg.dataset.compressed_file
        print(f"=== Decompressing {compressed_file_directory} ===")
        decompress(compressed_file_directory, self.datasets_root)

    def structure_dataset(self) -> None:
        """
        Standardize raw dataset folder using folder_structure module.

        Returns:
            None
        """
        if directory_not_exists(self.input_dir):
            raise NotADirectoryError(f"Dataset directory {self.input_dir} does not exist")

        summary = structure_folder(self.input_dir, self.cfg.dataset.include_classes)

        self.input_dir.rename(self.target_dir)

        # dataset_target = self.datasets_root / self.dataset_name
        # rename_directory(self.input_dir, dataset_target)
        self.write_ingestion_log(summary)

    def write_ingestion_log(self, summary: Dict[str, List[str] | int | List[Any]]) -> None:
        log_path = self.target_dir / "ingestion_log.json"
        summary["ingestion_time"] = datetime.now().isoformat()  # noqa
        with open(log_path, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"Saved ingestion log to {log_path}")


