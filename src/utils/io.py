import zipfile, tarfile
from pathlib import Path
from typing import List
import shutil

def directory_exists(root: Path) -> bool:
    """
    Check whether the directory exists.

    :param root:
    :return:
    """
    p = Path(root)
    return p.exists()

def is_file(file_path: Path) -> bool:
    """
    Check whether the file exists.

    :param file_path: File path.
    :return: True if the file exists, False otherwise.
    """
    return file_path.is_file()


def ensure_class_directories(root: Path, classes: List[str]) -> None:
    """
    Ensure that expected class subdirectories exist.

    :param root: Root directory of the dataset.
    :param classes: List of classes.
    :return: None
    """
    for cls in classes:
        class_dir = root / cls
        if not class_dir.exists():
            raise NotADirectoryError(class_dir)

def file_is_mask(path: Path) -> bool:
    """
    Detect mask files by name.

    :param path: Path to mask file
    :return: True if the 'mask' in name, False otherwise.
    """
    name = path.name.lower()
    return "mask" in name or name.endswith("_mask.png")

def decompress(compressed_file: Path, extract_dir: Path) -> None:
    """
    Decompress archive

    :param compressed_file: Path to compressed file
    :param extract_dir: Path to extract directory
    :return: None
    """
    if compressed_file.suffix == ".zip":
        with zipfile.ZipFile(compressed_file, "r") as z:
            z.extractall(extract_dir)
    elif compressed_file.suffix in [".tar", ".gz", ".tgz", ".xz"]:
        with tarfile.open(compressed_file, "r:*") as t:
            t.extractall(extract_dir)
    else:
        raise ValueError(f"Unsupported archive format: {compressed_file}")

    print(f"=== Extracted to: {extract_dir} ===")

def remove_directories_not_needed(root: Path, directories_to_keep: List[str]) -> None:
    """
    Remove directories not needed.

    :param root: Root directory of the dataset.
    :param directories_to_keep: List of directories to keep.
    :return: None
    """
    for entry in root.iterdir():
        if entry.name in directories_to_keep:
            continue
        if entry.suffix == ".json":
            continue
        shutil.rmtree(entry)

def remove_directory(root: Path) -> None:
    """
    Remove directory.

    :param root: Root directory to remove.
    :return: None
    """
    shutil.rmtree(root)

def move_file(src_file: Path, dst_file: Path) -> None:
    """
    Move file from src_path to dst_path.

    :param src_file: Source file to move.
    :param dst_file: Destination file to move.
    :return: None
    """
    shutil.move(src_file, dst_file)

def copy_file(src_file: Path, dst_file: Path) -> None:
    """
    Copy file from src_path to dst_path.

    :param src_file:
    :param dst_file:
    :return: None
    """
    shutil.copy(src_file, dst_file)