
import zipfile, tarfile
from pathlib import Path

def decompress(compressed_file: Path, extract_dir: Path) -> None:
    """ Decompress archive.
    :param compressed_file: File to decompress.
    :param extract_dir: Path to extract directory.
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

    print(f"Extracted to: {extract_dir}")
