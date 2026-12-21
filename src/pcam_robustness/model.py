"""CNN that scores PCam patches, and inference with a trained model."""

from collections.abc import Callable

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from pcam_robustness.data import MODELS_DIR, RESULTS_DIR

PATCH_SIDE_PIXELS = 96
CONVS_PER_BLOCK = 2  # beat one conv per block over 3 seeds (receptive field 36 px)


class TumorCNN(nn.Module):
    """Convolutional network that outputs one tumor logit per patch.

    Each block is two (3x3 convolution, batch normalization, ReLU) steps, then
    2x2 max pooling, which halves the image side, then optional spatial dropout.
    Dropout comes before the single output layer.

    Args:
        conv_channels: Filters in each block, e.g. [32, 64, 128].
        dropout: Share of features dropped before the output during training.
        spatial_dropout: Share of whole feature maps dropped after each block
            during training; 0 adds no layer, so older weights still load.
    """

    def __init__(
        self, conv_channels: list[int], dropout: float, spatial_dropout: float = 0.0
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in conv_channels:
            for _ in range(CONVS_PER_BLOCK):
                # Batch norm subtracts the mean and adds its own shift, so the
                # conv bias would be redundant.
                layers += [
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                ]
                in_channels = out_channels
            layers.append(nn.MaxPool2d(2))
            if spatial_dropout > 0:
                layers.append(nn.Dropout2d(spatial_dropout))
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


def load_model(run_name: str, device: torch.device) -> TumorCNN:
    """Rebuild a trained CNN from its saved settings and weights.

    Args:
        run_name: Name used by scripts/train_cnn.py, e.g. "plateau_seed_42".
        device: Where to put the model.

    Returns:
        The trained model.
    """
    results = yaml.safe_load((RESULTS_DIR / f"{run_name}.yaml").read_text())
    settings = results["config"]["model"]
    model = TumorCNN(
        settings["conv_channels"],
        settings["dropout"],
        settings.get("spatial_dropout", 0.0),  # runs saved before the setting had 0
    )
    weights = torch.load(MODELS_DIR / f"{run_name}.pt", map_location=device)
    model.load_state_dict(weights)
    return model.to(device)
