"""Score the final CNNs once on the held-out test set, for final reporting.

Each model's threshold is fixed at a 5% false-positive rate on clean
validation patches (as in scripts/robustness.py) and applied unchanged to the
test set. Run from the repository root, for example:

    uv run --no-sources python scripts/evaluate_test.py \
        --models plateau_seed_42 plateau_seed_43 plateau_seed_44
    uv run python scripts/evaluate_test.py --models plateau_seed_42 --quick
"""

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from pcam_robustness.data import load_config
from pcam_robustness.dataset import PCamDataset, load_split
from pcam_robustness.evaluate import (
    evaluate_scores,
    save_results,
    threshold_at_false_positive_rate,
)
from pcam_robustness.model import load_model, predict_probabilities
from pcam_robustness.training import select_device

QUICK_PATCHES = 256  # small check, under a minute on CPU
SUMMARY_METRICS = [
    "accuracy",
    "roc_auc",
    "sensitivity",
    "false_positive_rate",
    "sensitivity_at_5%_fpr",
]


def parse_arguments() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", required=True, help="runs in models/")
    parser.add_argument(
        "--quick", action="store_true", help="check the code on validation patches"
    )
    return parser.parse_args()


def score_model(
    run_name: str,
    valid_data: PCamDataset,
    test_data: PCamDataset,
    false_positive_rate: float,
    device: torch.device,
) -> dict:
    """Fix one model's threshold on validation, then score the test patches.

    Args:
        run_name: Name used by scripts/train_cnn.py, e.g. "plateau_seed_42".
        valid_data: Clean validation patches for the threshold.
        test_data: Patches to score.
        false_positive_rate: Validation false-positive rate that sets the threshold.
        device: Where to run the model.

    Returns:
        evaluate_scores metrics plus sensitivity and false-positive rate at the
        fixed threshold.
    """
    model = load_model(run_name, device)
    valid_probabilities = predict_probabilities(
        model, DataLoader(valid_data, batch_size=256, num_workers=4), device
    )
    threshold = threshold_at_false_positive_rate(
        valid_data.labels.numpy(), valid_probabilities, false_positive_rate
    )
    test_probabilities = predict_probabilities(
        model, DataLoader(test_data, batch_size=256, num_workers=4), device
    )
    metrics = evaluate_scores(test_data.labels.numpy(), test_probabilities, threshold)
    (true_negatives, false_positives), (misses, true_positives) = metrics[
        "confusion_matrix"
    ]
    return {
        **metrics,
        "sensitivity": true_positives / (true_positives + misses),
        "false_positive_rate": false_positives / (false_positives + true_negatives),
    }


def main() -> None:
    """Score every model on the test set and save one results file."""
    arguments = parse_arguments()
    data_seed = load_config("data")["seed"]
    false_positive_rate = load_config("robustness")["false_positive_rate"]
    limit = QUICK_PATCHES if arguments.quick else None
    valid_data = load_split("valid", 0, data_seed, limit)
    # The quick check stands validation in for test, so the test set is
    # first used in the real run.
    test_data = valid_data if arguments.quick else load_split("test", 0, data_seed)
    device = select_device()
    metrics = {}
    for run_name in arguments.models:
        metrics[run_name] = score_model(
            run_name, valid_data, test_data, false_positive_rate, device
        )
        print(f"{run_name} done", flush=True)
    summary = pd.DataFrame(metrics).T[SUMMARY_METRICS].astype(float)
    print(summary.agg(["mean", "std"]).round(3).to_string())
    config = {
        "models": arguments.models,
        "split": "valid (quick check)" if arguments.quick else "test",
        "patches": len(test_data),
        "data_seed": data_seed,
        "threshold_rule": f"{false_positive_rate:.0%} false-positive rate on "
        "clean validation",
    }
    save_results("test_quick" if arguments.quick else "test_final", config, metrics)


if __name__ == "__main__":
    main()
