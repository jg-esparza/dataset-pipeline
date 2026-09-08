
import hydra
from omegaconf import DictConfig

from src.dataset_setup.runner import DatasetSetUp
from src.preprocess.runner import Preprocessing
from src.split.runner import Split
from src.metadata.generator import MetadataGenerator

@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print("=== Config (resolved) ===")
    print(f"=== Working on {cfg.dataset.name} Dataset ===")
    if bool(cfg.pipeline.dataset_setup):
        print("\n=== Data Dataset SetUp ===")
        setup = DatasetSetUp(cfg)
        setup.run()
    if bool(cfg.pipeline.preprocess):
        print("\n=== Data Processing === ")
        processing = Preprocessing(cfg)
        processing.run()
    if bool(cfg.pipeline.split):
        print("\n=== Data Splitting ===")
        split_runner = Split(cfg)
        split_runner.run()
    if bool(cfg.pipeline.metadata):
        print("\n=== Generating metadata ===")
        metadata = MetadataGenerator(cfg)
        metadata.run()


if __name__ == "__main__":
    main()
