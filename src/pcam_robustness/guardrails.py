"""Input and output checks run before and after a model scores patches."""

import torch

PATCH_SHAPE = (3, 96, 96)


def check_images(images: torch.Tensor) -> None:
    """Reject batches that are not valid PCam-style patches.

    Args:
        images: Batch of patches, float in [0, 1], shape (patches, 3, 96, 96).

    Raises:
        ValueError: If the shape, type, or value range is wrong, or a value is
            not finite.
    """
    if images.ndim != 4 or tuple(images.shape[1:]) != PATCH_SHAPE:
        raise ValueError(f"expected shape (patches, 3, 96, 96), got {images.shape}")
    if not images.is_floating_point():
        raise ValueError(f"expected floating-point pixels, got {images.dtype}")
    if not torch.isfinite(images).all():
        raise ValueError("pixels contain NaN or infinite values")
    if images.min() < 0 or images.max() > 1:
        raise ValueError("pixels must be scaled to [0, 1]")


def check_probabilities(probabilities: torch.Tensor, patch_count: int) -> None:
    """Reject model outputs that are not one valid probability per patch.

    Args:
        probabilities: Model output after the sigmoid.
        patch_count: Number of patches that were scored.

    Raises:
        ValueError: If the shape is wrong or a value is not in [0, 1].
    """
    if tuple(probabilities.shape) != (patch_count,):
        raise ValueError(f"expected shape ({patch_count},), got {probabilities.shape}")
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities contain NaN or infinite values")
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("probabilities must be in [0, 1]")
