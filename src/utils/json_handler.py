import json
from pathlib import Path
from typing import Dict, Any


def write_json(json_file_path: Path, json_data: Dict[str, Any], indent:int = 4):
    """
    Write json file

    :param json_file_path: File path
    :param json_data: Data to write
    :param indent: Int for indent level
    :return: None
    """
    with open(json_file_path, 'w') as outfile:
        json.dump(json_data, outfile, indent=indent)

def read_json(json_file_path: Path) -> Dict[str, Any]:
    """
    Read json file

    :param json_file_path: File path
    :return: Dictionary of data from json file
    """
    with open(json_file_path) as f:
        meta = json.load(f)
    return meta
