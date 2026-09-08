
import hydra
from omegaconf import DictConfig

from src.dataset_setup.runner import DatasetSetUp
from src.preprocess.runner import Preprocessing
from src.split.runner import Split
from src.metadata.generator import MetadataGenerator

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logger.info("Starting pipeline on dataset: %s", cfg.dataset.name)
    if bool(cfg.pipeline.dataset_setup):
        setup = DatasetSetUp(cfg)
        setup.run()
    if bool(cfg.pipeline.preprocess):
        processing = Preprocessing(cfg)
        processing.run()
    if bool(cfg.pipeline.split):
        split_runner = Split(cfg)
        split_runner.run()
    if bool(cfg.pipeline.metadata):
        metadata = MetadataGenerator(cfg)
        metadata.run()


if __name__ == "__main__":
    main()
