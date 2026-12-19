"""Score trained CNNs on changed images: hue, saturation, blur, and noise.

Every model sees the same patches, noise, and severity levels. Each model's
threshold is set on clean validation patches (configs/robustness.yaml) and
kept fixed. Run from the repository root, for example:

    uv run --no-sources python scripts/robustness.py --models cnn_seed42 cnn_seed43
    uv run --no-sources python scripts/robustness.py --models cnn --quick
"""

import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from pcam_robustness.data import MODELS_DIR, RESULTS_DIR, load_config
from pcam_robustness.dataset import PCamDataset, load_split
from pcam_robustness.evaluate import save_results, threshold_at_false_positive_rate
from pcam_robustness.model import TumorCNN, predict_probabilities
from pcam_robustness.robustness import CHANGES, robustness_scores
from pcam_robustness.training import select_device

QUICK_PATCHES = 256  # small check, under a minute on CPU


def parse_arguments() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", required=True, help="runs in models/")
    parser.add_argument(
        "--split", default="valid", choices=["valid", "test"], help="test: final only"
    )
    parser.add_argument("--quick", action="store_true", help="tiny run to test setup")
    return parser.parse_args()


def load_model(run_name: str, device: torch.device) -> TumorCNN:
    """Rebuild a trained CNN from its saved settings and weights.

    Args:
        run_name: Name used by scripts/train_cnn.py.
        device: Where to put the model.

    Returns:
        The trained model.
    """
    results = yaml.safe_load((RESULTS_DIR / f"{run_name}.yaml").read_text())
    settings = results["config"]["model"]
    model = TumorCNN(settings["conv_channels"], settings["dropout"])
    weights = torch.load(MODELS_DIR / f"{run_name}.pt", map_location=device)
    model.load_state_dict(weights)
    return model.to(device)


def main() -> None:
    """Score every model under every change and save one results file."""
    arguments = parse_arguments()
    config = load_config("robustness")
    data_seed = load_config("data")["seed"]
    limit = QUICK_PATCHES if arguments.quick else None
    datasets = {
        split: load_split(split, 0, data_seed, limit)
        for split in {"valid", arguments.split}
    }

    def loader(dataset: PCamDataset) -> DataLoader:
        return DataLoader(
            dataset, config["batch_size"], num_workers=config["num_workers"]
        )

    device = select_device()
    thresholds, rows = {}, []
    for run_name in arguments.models:
        model = load_model(run_name, device)
        valid_data = datasets["valid"]
        clean = predict_probabilities(model, loader(valid_data), device)
        thresholds[run_name] = threshold_at_false_positive_rate(
            valid_data.labels.numpy(), clean, config["false_positive_rate"]
        )
        for change_name in CHANGES:
            rows += [
                {"model": run_name, **row}
                for row in robustness_scores(
                    model,
                    loader(datasets[arguments.split]),
                    change_name,
                    config[change_name],
                    thresholds[run_name],
                    config["noise_seed"],
                )
            ]
            print(rows[-1], flush=True)
    run_config = {
        **config,
        "models": arguments.models,
        "split": arguments.split,
        "patches": len(datasets[arguments.split]),
        "data_seed": data_seed,
        "thresholds": thresholds,
    }
    run_name = f"robustness_{arguments.split}" + ("_quick" if arguments.quick else "")
    save_results(run_name, run_config, {"rows": rows})


if __name__ == "__main__":
    main()
