"""CNN that scores PCam patches, and inference with a trained model."""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PATCH_SIDE_PIXELS = 96


class TumorCNN(nn.Module):
    """Convolutional network that outputs one tumor logit per patch.

    Each conv layer is a 3x3 convolution, optional batch normalization, ReLU,
    and 2x2 max pooling, which halves the image side. Dropout comes before the
    single output layer.

    Args:
        conv_channels: Filters in each conv layer, e.g. [32, 64, 128].
        dropout: Share of features dropped during training.
        batch_norm: Normalize each conv layer's outputs before the ReLU.
    """

    def __init__(
        self, conv_channels: list[int], dropout: float, batch_norm: bool = False
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in conv_channels:
            # Batch norm subtracts the mean and adds its own shift, so the conv
            # bias would be redundant.
            layers.append(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=not batch_norm)
            )
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        side_pixels = PATCH_SIDE_PIXELS // 2 ** len(conv_channels)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels * side_pixels**2, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Score a batch of patches.

        Args:
            images: Patches, float in [0, 1], shape (patches, 3, 96, 96).

        Returns:
            One logit per patch; the sigmoid gives the tumor probability.
        """
        return self.classifier(self.features(images)).squeeze(1)


def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    change: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> np.ndarray:
    """Tumor probability for every patch in a loader, in loader order.

    Args:
        model: Trained model.
        loader: Batches of (images, labels); labels are ignored.
        device: Where to run the model.
        change: Optional image change applied to each batch first (on CPU,
            so random noise is the same on every machine).

    Returns:
        One probability per patch.
    """
    model.eval()
    probabilities = []
    with torch.no_grad():
        for images, _ in loader:
            if change is not None:
                images = change(images)
            probabilities.append(torch.sigmoid(model(images.to(device))).cpu())
    return torch.cat(probabilities).numpy()
