
from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from datetime import datetime


class PreprocessingConfig(BaseModel):
    image_size: List[int]
    normalization: str
    augmentations_used: List[str]
    notes: Optional[str] = None


class SampleMetadata(BaseModel):
    id: str
    image_path: str
    mask_path: Optional[str] = None
    split: str
    width: int
    height: int

    pixel_stats: Dict[str, float] = Field(
        ..., example={"mean": 0.42, "std": 0.10, "min": 0.0, "max": 1.0}
    )

    mask_stats: Optional[Dict[str, float]] = Field(
        None, example={"area_percentage": 0.15}
    )

    labels: Optional[Dict[str, int]] = None


class DatasetMetadata(BaseModel):
    dataset_name: str
    version: str = "1.0.0"

    source: Dict[str, str]
    modality: str
    task_type: str

    num_samples: int
    date_processed: str = datetime.now().strftime("%Y-%m-%d")

    preprocessing: PreprocessingConfig

    splits: Dict[str, float]

    classes: Dict[str, object]

    instances: List[SampleMetadata]
