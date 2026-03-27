import pytest
import shutil

from omegaconf import OmegaConf

from ingest.ingestor import *

CFG = OmegaConf.create({
        "dataset": {
            "name": "structured_test_dataset",
            "directory": "test",
            "compressed_file": "dummy.zip",
            "download_link": "dummy_link"
        }
    })

TEST_CLASS = ["benign", "malignant"]

def test_correct_dataset_structure_with_classes(tmp_path):
    CFG["paths"]= {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"]= TEST_CLASS

    input_dataset_directory = CFG["dataset"]["directory"]
    dir_class_1 = tmp_path / input_dataset_directory / "benign"
    dir_class_2 = tmp_path / input_dataset_directory /"malignant"

    dir_class_1.mkdir(parents=True, exist_ok=True)
    dir_class_2.mkdir(parents=True, exist_ok=True)

    dataset_name = CFG["dataset"]["name"]

    target_images_dir = tmp_path / dataset_name /"images"
    target_masks_dir = tmp_path / dataset_name / "masks"

    ing = Ingestor(CFG)
    ing.structure_dataset()
    assert directory_not_exists(dir_class_1)
    assert directory_not_exists(dir_class_2)
    assert target_images_dir.is_dir()
    assert target_masks_dir.is_dir()

def test_incorrect_dataset_structure_with_classes(tmp_path):
    CFG["paths"]= {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"] = TEST_CLASS

    input_dataset_directory = CFG["dataset"]["directory"]
    dir_class_1 = tmp_path / input_dataset_directory / "benign"
    dir_class_2 = tmp_path / input_dataset_directory /"malignant"
    dir_class_1.mkdir(parents=True, exist_ok=True)
    dir_class_2.mkdir(parents=True, exist_ok=True)

    target_images_dir = tmp_path / input_dataset_directory /"images"
    target_masks_dir = tmp_path / input_dataset_directory / "masks"

    ing = Ingestor(CFG)
    ing.structure_dataset()
    assert directory_not_exists(target_images_dir)
    assert directory_not_exists(target_masks_dir)

def test_correct_dataset_structure_without_classes(tmp_path):

    CFG["paths"] = {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"] = None

    input_dataset_directory = CFG["dataset"]["directory"]

    dir_class_1 = tmp_path / input_dataset_directory / "images"
    dir_class_2 = tmp_path / input_dataset_directory / "masks"

    dir_class_1.mkdir(parents=True, exist_ok=True)
    dir_class_2.mkdir(parents=True, exist_ok=True)

    dataset_name = CFG["dataset"]["name"]
    target_images_dir = tmp_path / dataset_name / "images"
    target_masks_dir = tmp_path / dataset_name / "masks"

    ing = Ingestor(CFG)
    ing.structure_dataset()
    assert directory_not_exists(dir_class_1)
    assert directory_not_exists(dir_class_2)
    assert target_images_dir.is_dir()
    assert target_masks_dir.is_dir()

def test_incorrect_dataset_structure_without_classes(tmp_path):

    CFG["paths"] = {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"] = None

    input_dataset_directory = CFG["dataset"]["directory"]

    dir_class_1 = tmp_path / input_dataset_directory / "images"
    dir_class_2 = tmp_path / input_dataset_directory / "masks"

    dir_class_1.mkdir(parents=True, exist_ok=True)
    dir_class_2.mkdir(parents=True, exist_ok=True)

    target_images_dir = tmp_path / input_dataset_directory / "images"
    target_masks_dir = tmp_path / input_dataset_directory / "masks"

    ing = Ingestor(CFG)
    ing.structure_dataset()
    assert directory_not_exists(target_images_dir)
    assert directory_not_exists(target_masks_dir)

def test_ingestion_log_exist(tmp_path):

    CFG["paths"] = {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"] = None

    dataset_name = CFG["dataset"]["name"]

    target_dataset_directory = tmp_path / dataset_name
    target_dataset_directory.mkdir(parents=True, exist_ok=True)

    file_path = tmp_path / target_dataset_directory / "ingestion_log.json"

    summary_test = {
        "dummy": 0
    }
    ing = Ingestor(CFG)

    ing.write_ingestion_log(summary_test)
    assert file_path.is_file()


def test_ingestion_log_wrong_directory(tmp_path):

    CFG["paths"] = {"datasets_raw": str(tmp_path)}
    CFG["dataset"]["include_classes"] = None

    input_dataset_directory = CFG["dataset"]["directory"]

    input_dataset_directory = tmp_path / input_dataset_directory

    input_dataset_directory.mkdir(parents=True, exist_ok=True)

    summary_test = {
        "dummy": 0
    }
    ing = Ingestor(CFG)

    with pytest.raises(FileNotFoundError):
        ing.write_ingestion_log(summary_test)


