"""Download PatchCamelyon (PCam) and read its labels and patches.

PCam is published on Zenodo (record 2546921) as gzip-compressed HDF5 files,
one images file ("x") and one labels file ("y") per split, plus a metadata CSV.
"""

import gzip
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

# Seeded training subset for CPU work (the full training images are 7 GB).
SUBSET_INDICES_PATH = PROCESSED_DATA_DIR / "train_subset_indices.csv"
SUBSET_IMAGES_PATH = PROCESSED_DATA_DIR / "train_subset_x.h5"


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


def make_train_subset(size: int, seed: int) -> None:
    """Save a seeded subset of the training patches, without repeats.

    Needs the full training images in data/raw, so it runs on Amarel
    (scripts/make_subset.slurm); then copy data/processed/ to the Chromebook.

    Args:
        size: Number of patches to keep.
        seed: Random seed for the draw.
    """
    indices = draw_subset(first_copies(load_metadata("train")), size, seed)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"index": indices}).to_csv(SUBSET_INDICES_PATH, index=False)
    with (
        h5py.File(RAW_DATA_DIR / file_name("train", "x")) as source,
        h5py.File(SUBSET_IMAGES_PATH, "w") as target,
    ):
        target.create_dataset("x", data=source["x"][indices], chunks=(32, 96, 96, 3))


def load_config(name: str) -> dict:
    """Read a settings file from configs/.

    Args:
        name: File name without ".yaml", e.g. "data".

    Returns:
        The settings.
    """
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
