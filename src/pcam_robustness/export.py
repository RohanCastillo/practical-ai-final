"""Export the final CNN to ONNX and score patches with ONNX Runtime."""

import copy
from pathlib import Path

import onnxruntime
import torch
from torch import nn

from pcam_robustness.guardrails import check_images, check_probabilities
from pcam_robustness.model import PATCH_SIDE_PIXELS


def export_onnx(model: nn.Module, path: Path) -> None:
    """Save a trained model, with the sigmoid included, as an ONNX file.

    The file takes float patches in [0, 1], shape (patches, 3, 96, 96), for any
    number of patches, and returns one tumor probability per patch.

    Args:
        model: Trained model that returns one logit per patch.
        path: Where to write the .onnx file.
    """
    model_with_sigmoid = nn.Sequential(copy.deepcopy(model), nn.Sigmoid()).cpu()
    model_with_sigmoid.eval()
    example = torch.rand(2, 3, PATCH_SIDE_PIXELS, PATCH_SIDE_PIXELS)
    program = torch.onnx.export(
        model_with_sigmoid,
        (example,),
        input_names=["images"],
        output_names=["tumor_probability"],
        dynamic_shapes=({0: torch.export.Dim("patches")},),  # any batch size
        dynamo=True,
        verbose=False,
    )
    assert program is not None  # the dynamo exporter always returns a program
    path.parent.mkdir(exist_ok=True)
    program.save(path, external_data=False)  # weights inside the one file


def onnx_probabilities(
    session: onnxruntime.InferenceSession, images: torch.Tensor
) -> torch.Tensor:
    """Score patches with an exported model, with guardrails before and after.

    Args:
        session: ONNX Runtime session for a file saved by export_onnx.
        images: Patches, float in [0, 1], shape (patches, 3, 96, 96).

    Returns:
        One tumor probability per patch.

    Raises:
        ValueError: If the input patches or the output probabilities are invalid.
    """
    check_images(images)
    (probabilities,) = session.run(None, {"images": images.float().numpy()})
    probabilities = torch.from_numpy(probabilities)
    check_probabilities(probabilities, len(images))
    return probabilities


def max_onnx_difference(
    model: nn.Module, session: onnxruntime.InferenceSession, images: torch.Tensor
) -> float:
    """Largest gap between PyTorch and ONNX probabilities on the same patches.

    Args:
        model: The trained PyTorch model that was exported.
        session: ONNX Runtime session for the exported file.
        images: Patches, float in [0, 1], shape (patches, 3, 96, 96).

    Returns:
        The largest absolute difference in tumor probability.
    """
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        torch_probabilities = torch.sigmoid(model(images.to(device))).cpu()
    difference = torch_probabilities - onnx_probabilities(session, images)
    return float(difference.abs().max())
