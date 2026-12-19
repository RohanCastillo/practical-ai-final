"""Train the CNN on PCam and save the model, losses, and validation metrics.

Meant for Amarel (see train_cnn.slurm), where the full training set fits. Run
from the repository root, for example:

    uv run --no-sources python scripts/train_cnn.py --run-name cnn_full
    uv run --no-sources python scripts/train_cnn.py --quick
    uv run --no-sources python scripts/train_cnn.py --set learning_rate=0.0003
"""

import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from pcam_robustness.data import (
    MODELS_DIR,
    RAW_DATA_DIR,
    download_file,
    draw_subset,
    file_name,
    first_copies,
    load_config,
    load_labels,
    load_metadata,
)
from pcam_robustness.dataset import PCamDataset
from pcam_robustness.evaluate import evaluate_scores, save_results
from pcam_robustness.model import predict_probabilities
from pcam_robustness.training import select_device, train_cnn

QUICK_PATCHES = {"train": 512, "valid": 256}  # small check, under a minute on CPU


def parse_arguments() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", default="cnn", help="name for saved files")
    parser.add_argument(
        "--train-patches",
        type=int,
        default=0,
        help="seeded subset size (20000 matches the local subset); 0 uses all",
    )
    parser.add_argument("--quick", action="store_true", help="tiny run to test setup")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a configs/cnn.yaml setting, e.g. dropout=0.5",
    )
    return parser.parse_args()


def load_split(
    split: str, patch_count: int, seed: int, limit: int | None = None
) -> PCamDataset:
    """Download a split if needed and build its dataset without repeated patches.

    Args:
        split: "train" or "valid".
        patch_count: Seeded subset size; 0 keeps every patch.
        seed: Seed for the subset.
        limit: Keep only the first this many patches (quick runs).

    Returns:
        The split's dataset.
    """
    for part in ["x", "y", "meta"]:
        download_file(split, part)
    indices = first_copies(load_metadata(split))
    if patch_count:
        indices = draw_subset(indices, patch_count, seed)
    indices = indices[:limit]
    images_path = RAW_DATA_DIR / file_name(split, "x")
    return PCamDataset(images_path, load_labels(split), indices)


def score(model: torch.nn.Module, dataset: PCamDataset, config: dict) -> dict:
    """Metrics for one split at a 0.5 probability threshold.

    Args:
        model: Trained model.
        dataset: Patches to score.
        config: CNN settings (batch size and workers).

    Returns:
        Metrics from evaluate_scores.
    """
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], num_workers=config["num_workers"]
    )
    device = next(model.parameters()).device
    probabilities = predict_probabilities(model, loader, device)
    return evaluate_scores(dataset.labels.numpy().astype(int), probabilities, 0.5)


def main() -> None:
    """Train, evaluate, and save one CNN run."""
    arguments = parse_arguments()
    config = load_config("cnn")
    for setting in arguments.set:
        key, value = setting.split("=", 1)
        config[key] = yaml.safe_load(value)
    seed = load_config("data")["seed"]
    if arguments.quick:
        config["max_epochs"] = 2
    limits = QUICK_PATCHES if arguments.quick else {"train": None, "valid": None}
    train_data = load_split("train", arguments.train_patches, seed, limits["train"])
    valid_data = load_split("valid", 0, seed, limits["valid"])
    device = select_device()
    print(f"device: {device}, train: {len(train_data)}, valid: {len(valid_data)}")
    model, history = train_cnn(train_data, valid_data, config, device)
    for row in history:
        print(row, flush=True)
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / f"{arguments.run_name}.pt")
    metrics = {
        split: score(model, data, config)
        for split, data in [("train", train_data), ("valid", valid_data)]
    }
    run_config = {
        "model": config,
        "data": {
            "seed": seed,
            "train_patches": len(train_data),
            "valid_patches": len(valid_data),
            "repeats_removed": True,
        },
        "device": str(device),
        "threshold": 0.5,
    }
    save_results(arguments.run_name, run_config, {**metrics, "history": history})
    print(
        "valid:",
        {
            key: value
            for key, value in metrics["valid"].items()
            if not isinstance(value, list)
        },
    )


if __name__ == "__main__":
    main()
