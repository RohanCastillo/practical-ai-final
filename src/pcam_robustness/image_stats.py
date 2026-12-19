"""Per-patch image statistics for data checks and the non-ML rule.

Every function takes a batch of patches as a float tensor in [0, 1] with shape
(patches, 3, 96, 96) and returns one value per patch.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from skimage.color import rgb2hed
from torch.utils.data import DataLoader

# The label depends only on this region: pixels 32-63 in each direction.
CENTER = slice(32, 64)


def mean_saturation(images: torch.Tensor) -> torch.Tensor:
    """Mean color saturation, (max - min) / max over RGB; low for white glass.

    Args:
        images: Batch of patches.

    Returns:
        Mean saturation per patch, from 0 (gray or white) to 1.
    """
    brightest = images.amax(dim=1)
    darkest = images.amin(dim=1)
    saturation = (brightest - darkest) / brightest.clamp(min=1e-6)
    return saturation.mean(dim=(1, 2))


def center_hematoxylin(images: torch.Tensor) -> torch.Tensor:
    """Mean hematoxylin (purple nuclear stain) density in the center 32x32.

    Color deconvolution splits each pixel into hematoxylin, eosin, and DAB
    stain densities; tumor regions are crowded with dark nuclei.

    Args:
        images: Batch of patches.

    Returns:
        Mean hematoxylin density per patch; higher means more nuclear stain.
    """
    center = images[:, :, CENTER, CENTER].permute(0, 2, 3, 1).numpy()
    hematoxylin = rgb2hed(center)[..., 0]
    return torch.from_numpy(hematoxylin.mean(axis=(1, 2)))


def batch_statistics(
    loader: DataLoader, statistics: dict[str, Callable[[torch.Tensor], torch.Tensor]]
) -> pd.DataFrame:
    """Compute statistics for every patch, one batch at a time.

    Args:
        loader: Batches of (images, labels), in a fixed order.
        statistics: Column name to a function returning one value per patch.

    Returns:
        One row per patch, with each statistic and the label.
    """
    columns: dict[str, list[np.ndarray]] = {name: [] for name in [*statistics, "label"]}
    for images, labels in loader:
        for name, statistic in statistics.items():
            columns[name].append(statistic(images).numpy())
        columns["label"].append(labels.numpy().astype(int))
    return pd.DataFrame(
        {name: np.concatenate(parts) for name, parts in columns.items()}
    )
