import json

from pathlib import Path
from .schema import DatasetMetadata

def save_metadata_json(metadata: DatasetMetadata, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata.dict(), f, indent=4)
    print(f"Metadata saved to {output_path}")
