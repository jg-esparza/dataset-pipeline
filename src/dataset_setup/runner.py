from pathlib import Path
from typing import List, Dict, Any

from datetime import datetime

from omegaconf import DictConfig

from .folder_structure import structure_folder
from src.utils.json_handler import write_json
from src.utils.io import directory_exists, decompress

import logging

logger = logging.getLogger(__name__)

class DatasetSetUp:
    """ Ingestion runner.

    This class coordinates dataset ingestion, including:
      1. Decompression
      2. Structural normalization (images/ + masks/)
      3. Logging
      4. Renaming to canonical directory

    Usage:
    import IngestionRunner

    ingestion_runner = IngestionRunner(cfg)
    ingestion_runner.run()
    """
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        # Datasets directory
        self.datasets_root = Path(cfg.paths.datasets_raw)
        # Dataset
        self.dataset_name = str(cfg.dataset.name)
        self.web_link = str(cfg.dataset.web_link)
        self.download_link = str(cfg.dataset.download_link)
        # Folder inside compressed file
        self.input_dir = self.datasets_root / cfg.dataset.directory
        # File target dataset directory
        self.target_dir = self.datasets_root / cfg.dataset.name

    # -------------------------------------------------------------------------
    # UTILITY HELPERS
    # -------------------------------------------------------------------------
    def decompress(self) -> None:
        """
        Decompress the dataset archive based on config path.

        :return: None.
        """
        compressed_file_directory = self.datasets_root / self.cfg.dataset.compressed_file
        if directory_exists(compressed_file_directory):
            logger.debug(f"Decompressing {compressed_file_directory}")
            decompress(compressed_file_directory, self.datasets_root)
            logger.info(f"Extracted to {self.datasets_root}")
        else:
            raise NotADirectoryError(f"Dataset directory {self.input_dir} does not exist\n"
                                     f"Please download the dataset manually from {self.web_link}\n"
                                     f"Or click here to start the automatic download {self.download_link}\n"
                                     f"Store the dataset into: {self.datasets_root}")

    def structure_dataset(self) -> None:
        """
        Standardize raw dataset folder using folder_structure module.

        :return: None.
        """
        if not directory_exists(self.input_dir):
            raise NotADirectoryError(f"Dataset directory {self.input_dir} does not exist")

        summary = structure_folder(self.input_dir, self.cfg.dataset.include_classes)

        logger.debug(f"Rename dataset directory to {self.target_dir}")
        self.input_dir.rename(self.target_dir)

        self.write_ingestion_log(summary)

    # -------------------------------------------------------------------------
    # INGESTION METADATA HELPERS
    # -------------------------------------------------------------------------
    def write_ingestion_log(self, summary: Dict[str, List[str] | int | List[Any]]) -> None:
        """
        Writes dataset setup log into a JSON file.

        :param summary: Dictionary of ingestion log information.
        :return: None.
        """
        log_path = self.target_dir / "dataset_setup_log.json"
        summary["setup_time"] = datetime.now().isoformat()  # noqa
        write_json(log_path, summary)
        logger.info(f"Dataset setup log saved in {log_path}")

    # -------------------------------------------------------------------------
    # MAIN LOGIC
    # -------------------------------------------------------------------------
    def run(self):
        """
        Run Dataset Setup process.

        :return: None.
        """
        self.decompress()
        self.structure_dataset()
