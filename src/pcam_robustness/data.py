"""Download PatchCamelyon (PCam) and read its labels and patches.

PCam is published on Zenodo (record 2546921) as gzip-compressed HDF5 files,
one images file ("x") and one labels file ("y") per split, plus a metadata CSV.
"""

import gzip
import io
import shutil
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

# src/pcam_robustness/data.py -> parents[2] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ZENODO_URL = "https://zenodo.org/api/records/2546921/files/{name}/content"
TIMEOUT_SECONDS = 60  # raise instead of hanging if the connection stalls
SPLITS = ["train", "valid", "test"]

# Layout of PCam's image files, checked against h5py on the validation file:
# chunks of 32 patches in order, with fixed-size index nodes between some.
CHUNK_SHAPE = (32, 96, 96, 3)  # patches, height, width, RGB
CHUNK_BYTES = 32 * 96 * 96 * 3
INDEX_SIGNATURE = b"TREE\x01"
INDEX_BYTES = 3656
HEADER_BYTES = 4096  # the first index node starts within these bytes


def file_name(split: str, part: str) -> str:
    """Name of a PCam file on Zenodo, without the ".gz" ending.

    Args:
        split: "train", "valid", or "test".
        part: "x" (images), "y" (labels), or "meta" (metadata CSV).

    Returns:
        The file name, e.g. "camelyonpatch_level_2_split_valid_x.h5".
    """
    ending = "csv" if part == "meta" else "h5"
    return f"camelyonpatch_level_2_split_{split}_{part}.{ending}"


def download_file(split: str, part: str, folder: Path = RAW_DATA_DIR) -> Path:
    """Download one PCam file and unzip it, unless it is already on disk.

    The compressed download is deleted after unzipping to save disk space.

    Args:
        split: "train", "valid", or "test".
        part: "x", "y", or "meta".
        folder: Where to save the file.

    Returns:
        Path of the unzipped file.
    """
    path = folder / file_name(split, part)
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    remote_name = path.name if part == "meta" else f"{path.name}.gz"
    download_path = folder / remote_name
    url = ZENODO_URL.format(name=remote_name)
    with (
        urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response,
        download_path.open("wb") as target,
    ):
        shutil.copyfileobj(response, target)
    if part != "meta":
        with gzip.open(download_path) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        download_path.unlink()
    return path


def load_labels(split: str, folder: Path = RAW_DATA_DIR) -> np.ndarray:
    """Read a split's labels: 1 if the center 32x32 region contains tumor.

    Args:
        split: "train", "valid", or "test".
        folder: Folder holding the downloaded files.

    Returns:
        One 0/1 label per patch.
    """
    with h5py.File(folder / file_name(split, "y")) as labels_file:
        return labels_file["y"][:].reshape(-1)


def load_metadata(split: str, folder: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Read a split's metadata CSV (source slide and patch coordinates).

    Args:
        split: "train", "valid", or "test".
        folder: Folder holding the downloaded files.

    Returns:
        One row per patch, in the same order as the images and labels.
    """
    return pd.read_csv(folder / file_name(split, "meta"))


def take_patches(stream: io.BufferedIOBase, indices: np.ndarray) -> np.ndarray:
    """Read a PCam images file once, front to back, keeping only some patches.

    One pass means the 7 GB training file can be read while it downloads,
    without saving it.

    Args:
        stream: The uncompressed images file, read from the start.
        indices: Patch numbers to keep, sorted and without repeats.

    Returns:
        The kept patches, shape (len(indices), 96, 96, 3), in index order.
    """
    chunk_numbers, positions = np.divmod(indices, CHUNK_SHAPE[0])
    data = stream.read(HEADER_BYTES)
    data = data[data.index(INDEX_SIGNATURE) :]
    kept = []
    for chunk_number in range(chunk_numbers[-1] + 1):
        data += stream.read(CHUNK_BYTES + INDEX_BYTES - len(data))
        while data.startswith(INDEX_SIGNATURE):
            data = data[INDEX_BYTES:] + stream.read(INDEX_BYTES)
        chunk = np.frombuffer(data[:CHUNK_BYTES], np.uint8).reshape(CHUNK_SHAPE)
        kept.append(chunk[positions[chunk_numbers == chunk_number]])
        data = data[CHUNK_BYTES:]
    return np.concatenate(kept)


def download_patches(split: str, indices: np.ndarray, output_path: Path) -> None:
    """Stream a split's compressed images from Zenodo and save only some patches.

    Args:
        split: "train", "valid", or "test".
        indices: Patch numbers to keep, sorted and without repeats.
        output_path: HDF5 file to write, with the patches in an "x" dataset.
    """
    url = ZENODO_URL.format(name=f"{file_name(split, 'x')}.gz")
    with (
        urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response,
        gzip.GzipFile(fileobj=response) as stream,
    ):
        patches = take_patches(stream, indices)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as output:
        output.create_dataset("x", data=patches, chunks=CHUNK_SHAPE)


def first_copies(metadata: pd.DataFrame) -> np.ndarray:
    """Row numbers of the first patch at each slide position.

    Patches at the same slide and coordinates are identical copies, so keeping
    only the first removes the repeats.

    Args:
        metadata: A split's metadata, one row per patch.

    Returns:
        Row numbers to keep, in order.
    """
    return np.flatnonzero(~metadata.duplicated(["wsi", "coord_x", "coord_y"]))


def draw_subset(candidates: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Draw a seeded random subset of patch numbers.

    Args:
        candidates: Patch numbers to draw from, e.g. the first copies.
        size: Number of patches to draw.
        seed: Random seed.

    Returns:
        Sorted patch numbers, without repeats.
    """
    generator = np.random.default_rng(seed)
    return np.sort(generator.choice(candidates, size, replace=False))


def load_config(name: str) -> dict:
    """Read a settings file from configs/.

    Args:
        name: File name without ".yaml", e.g. "data".

    Returns:
        The settings.
    """
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
