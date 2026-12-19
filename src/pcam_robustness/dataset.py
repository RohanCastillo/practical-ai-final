"""PyTorch Dataset that reads PCam patches lazily from an HDF5 file."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PCamDataset(Dataset):
    """PCam patches as float tensors in [0, 1], shape (3, 96, 96), with labels.

    Images stay on disk and are read one at a time. The HDF5 file is opened on
    first use, so each DataLoader worker process opens its own handle.

    Args:
        images_path: HDF5 file with an "x" dataset of shape (patches, 96, 96, 3).
        labels: One 0/1 label per patch in the file.
        indices: Patch numbers in the file to use, e.g. without repeats.
    """

    def __init__(
        self, images_path: Path, labels: np.ndarray, indices: np.ndarray
    ) -> None:
        self.images_path = images_path
        self.indices = indices
        self.labels = torch.tensor(labels[indices], dtype=torch.float32)
        self.images_file: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.images_file is None:
            self.images_file = h5py.File(self.images_path, "r")
        pixels = torch.from_numpy(self.images_file["x"][self.indices[position]])
        image = pixels.permute(2, 0, 1).float() / 255
        return image, self.labels[position]
