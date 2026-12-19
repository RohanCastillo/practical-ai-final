"""Integrated Gradients attributions and how much of them fall in the center.

The label depends only on the center 32x32 of each 96x96 patch. If the model
uses the center, more than CENTER_AREA_SHARE (11%) of its attribution lands
there.
"""

import torch
from captum.attr import IntegratedGradients
from torch import nn

from pcam_robustness.image_stats import CENTER

CENTER_AREA_SHARE = 32**2 / 96**2  # share expected if attribution were uniform


def attribution_maps(
    model: nn.Module, images: torch.Tensor, steps: int = 50
) -> torch.Tensor:
    """Pixel importance for the tumor score, by Integrated Gradients.

    The baseline is a white patch (empty glass), so the attribution says how
    the tissue in each pixel moved the score away from "no tissue".

    Args:
        model: Trained model that returns one logit per patch.
        images: Patches, float in [0, 1], shape (patches, 3, 96, 96).
        steps: Points on the path from baseline to image; more is more exact.

    Returns:
        Absolute attribution summed over color channels, shape (patches, 96, 96).
    """
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    attributions = IntegratedGradients(model).attribute(
        images,
        baselines=torch.ones_like(images),
        n_steps=steps,
        internal_batch_size=256,
    )
    return attributions.abs().sum(dim=1).detach().cpu()


def center_share(maps: torch.Tensor) -> torch.Tensor:
    """Share of each patch's total attribution inside the center 32x32.

    Args:
        maps: Attribution maps, shape (patches, 96, 96).

    Returns:
        One share per patch, from 0 to 1; compare with CENTER_AREA_SHARE.
    """
    return maps[:, CENTER, CENTER].sum(dim=(1, 2)) / maps.sum(dim=(1, 2))
