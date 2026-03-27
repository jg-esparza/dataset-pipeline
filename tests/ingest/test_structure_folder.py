import pytest

from ingest.folder_structure import *

def test_folder_already_structured(tmp_path):
    images_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    assert folder_already_structured(tmp_path)

def test_folder_not_structured(tmp_path):
    assert not folder_already_structured(tmp_path)

def test_class_directories_not_exist(tmp_path):
    list_class = ["test1"]
    with pytest.raises(Exception):
        ensure_class_directories(tmp_path, list_class)

def test_renamed_directory_exists(tmp_path):
    dir_1 = tmp_path / "test1"
    dir_2 = tmp_path / "test2"
    dir_1.mkdir(parents=True, exist_ok=True)
    rename_directory(dir_1, dir_2)
    assert directory_not_exists(dir_1)
    assert dir_2.exists()
    shutil.rmtree(dir_2)
    assert directory_not_exists(dir_2)

def test_file_name_with_spaces(tmp_path):
    name = "test 1"
    name = clean_file_name(name)
    assert "test1" == name

def test_file_is_mask(tmp_path):
    assert is_mask_file(tmp_path / "test1_mask.png")
    assert is_mask_file(tmp_path / "test1 mask.jpg")

def test_file_not_is_mask(tmp_path):
    assert not is_mask_file(tmp_path / "test1.png")

def test_file_count_is_zero(tmp_path):
    images_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    summary_test = {}
    summary_test = dataset_summary(tmp_path, summary_test)
    assert summary_test["image_count"] == 0
    assert summary_test["mask_count"] == 0
    shutil.rmtree(images_dir)
    shutil.rmtree(mask_dir)

def test_structure_folder(tmp_path):
    test_classes = ["benign", "malignant"]
    benign_class = tmp_path / "benign"
    malignant_class = tmp_path / "malignant"
    benign_class.mkdir(parents=True, exist_ok=True)
    malignant_class.mkdir(parents=True, exist_ok=True)
    summary_test = structure_folder(tmp_path, test_classes)
    assert summary_test["classes_processed"] == test_classes
    assert summary_test["image_count"] == 0
    assert summary_test["mask_count"] == 0
    assert summary_test["warnings"] == []