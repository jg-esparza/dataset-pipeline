
import hydra
from omegaconf import DictConfig

from dataset_setup.runner import Ingestion
from preprocess.runner import Preprocessing
from split.runner import Split
from metadata.generator import MetadataGenerator

@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print("=== Config (resolved) ===")
    print(f"=== Working on {cfg.dataset.name} Dataset ===")

    print("\n=== Data Ingestion ===")
    ing = Ingestion(cfg)
    ing.run()

    print("\n=== Data Processing === ")
    processing = Preprocessing(cfg)
    processing.run()

    print("\n=== Data Splitting ===")
    split_runner = Split(cfg)
    split_runner.run()

    print("\n=== Generating metadata ===")
    metadata = MetadataGenerator(cfg)
    metadata.run()


if __name__ == "__main__":
    main()
