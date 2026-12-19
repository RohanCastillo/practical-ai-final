"""Image changes for the robustness tests, and model scores under each change.

Each change takes a batch of patches (float in [0, 1], shape (patches, 3, 96,
96)) and one severity level, and returns changed patches in [0, 1].
"""

import math
from collections.abc import Callable

import torch
import torchvision.transforms.functional as image_functions
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from pcam_robustness.model import predict_probabilities


def shift_hue(images: torch.Tensor, hue_shift_degrees: float) -> torch.Tensor:
    """Rotate every color around the color wheel, as a stain-color change.

    Args:
        images: Batch of patches.
        hue_shift_degrees: Shift from -180 to 180; 0 leaves images unchanged.

    Returns:
        The shifted patches.
    """
    if hue_shift_degrees == 0:  # skip the color round trip's rounding errors
        return images
    return image_functions.adjust_hue(images, hue_shift_degrees / 360)


def scale_saturation(images: torch.Tensor, saturation_scale: float) -> torch.Tensor:
    """Make colors weaker or stronger, as lighter or heavier staining.

    Args:
        images: Batch of patches.
        saturation_scale: 1 leaves images unchanged, 0 makes them gray, above
            1 makes colors stronger.

    Returns:
        The rescaled patches.
    """
    return image_functions.adjust_saturation(images, saturation_scale)


def blur(images: torch.Tensor, blur_sigma_pixels: float) -> torch.Tensor:
    """Gaussian blur, as an out-of-focus scan.

    Args:
        images: Batch of patches.
        blur_sigma_pixels: Blur width; 0 leaves images unchanged.

    Returns:
        The blurred patches.
    """
    if blur_sigma_pixels == 0:
        return images
    kernel_size = 2 * math.ceil(3 * blur_sigma_pixels) + 1  # covers +-3 sigma
    return image_functions.gaussian_blur(
        images, [kernel_size, kernel_size], [blur_sigma_pixels, blur_sigma_pixels]
    )


def add_noise(images: torch.Tensor, noise_snr_db: float) -> torch.Tensor:
    """Add Gaussian noise at a signal-to-noise ratio, as scanner sensor noise.

    The signal power is each patch's mean squared pixel value. Values are
    clipped back to [0, 1], as a real image file would be.

    Args:
        images: Batch of patches.
        noise_snr_db: Signal-to-noise ratio in dB; lower is noisier, and
            infinity leaves images unchanged.

    Returns:
        The noisy patches.
    """
    signal_power = images.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    noise_std = (signal_power / 10 ** (noise_snr_db / 10)).sqrt()
    return (images + noise_std * torch.randn_like(images)).clamp(0, 1)


# Config key (the severity's name and unit) for each change.
CHANGES: dict[str, Callable[[torch.Tensor, float], torch.Tensor]] = {
    "hue_shift_degrees": shift_hue,
    "saturation_scale": scale_saturation,
    "blur_sigma_pixels": blur,
    "noise_snr_db": add_noise,
}


def robustness_scores(
    model: nn.Module,
    loader: DataLoader,
    change_name: str,
    levels: list[float],
    threshold: float,
    noise_seed: int,
) -> list[dict]:
    """Score a model on the same patches at each severity of one change.

    The threshold stays fixed (chosen on clean validation patches), so a
    change that shifts all scores shows up as missed tumors or false alarms.

    Args:
        model: Trained model.
        loader: Unshuffled batches of (images, labels).
        change_name: A key of CHANGES.
        levels: Severities to test, from no change to strongest.
        threshold: Fixed probability at or above which a patch is tumor.
        noise_seed: Reset before every level, so noise is identical for
            every model.

    Returns:
        One row per level: level, ROC-AUC, sensitivity, and false-positive
        rate at the fixed threshold.
    """
    labels = loader.dataset.labels.numpy().astype(bool)  # type: ignore[attr-defined]
    device = next(model.parameters()).device
    change = CHANGES[change_name]
    rows = []
    for level in levels:

        def changed(images: torch.Tensor, level: float = level) -> torch.Tensor:
            return change(images, level)

        torch.manual_seed(noise_seed)
        probabilities = predict_probabilities(model, loader, device, changed)
        flagged = probabilities >= threshold
        rows.append(
            {
                "change": change_name,
                "level": level,
                "roc_auc": float(roc_auc_score(labels, probabilities)),
                "sensitivity": float(flagged[labels].mean()),
                "false_positive_rate": float(flagged[~labels].mean()),
            }
        )
    return rows
