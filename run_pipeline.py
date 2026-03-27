
import hydra
from omegaconf import DictConfig

from src.ingest.ingestor import Ingestor

@hydra.main(version_base="1.3", config_path="./configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print("=== Config (resolved) ===")
    ing = Ingestor(cfg)
    print(f"=== {cfg.dataset.name} Ingestion ===")
    ing.decompress()
    ing.structure_dataset()

if __name__ == "__main__":
    main()