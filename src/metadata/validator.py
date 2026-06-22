
from pydantic import ValidationError
from .schema import DatasetMetadata

def validate_metadata(metadata_dict):
    try:
        meta = DatasetMetadata(**metadata_dict)
        return True, meta
    except ValidationError as e:
        return False, e.errors()
