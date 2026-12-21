"""Score tumor predictions and save each run's settings and metrics."""

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from pcam_robustness.data import RESULTS_DIR

# False-positive rates at which to report sensitivity (share of tumors found).
FALSE_POSITIVE_RATES = [0.01, 0.05, 0.10]


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximizes sensitivity + specificity (Youden's J).

    Choose it on training data, then apply it unchanged to other splits.

    Args:
        labels: 1 for tumor, 0 otherwise.
        scores: One score per patch; higher means more likely tumor.

    Returns:
        The score at or above which a patch is called tumor.
    """
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    return float(thresholds[np.argmax(true_positive_rate - false_positive_rate)])


def sensitivity_at_false_positive_rate(
    labels: np.ndarray, scores: np.ndarray, false_positive_rate: float
) -> float:
    """Highest sensitivity reachable without exceeding a false-positive rate.

    Args:
        labels: 1 for tumor, 0 otherwise.
        scores: One score per patch; higher means more likely tumor.
        false_positive_rate: Largest allowed share of normal patches flagged.

    Returns:
        Share of tumor patches flagged at that operating point.
    """
    rates, true_positive_rate, _ = roc_curve(labels, scores)
    return float(true_positive_rate[rates <= false_positive_rate].max())


def threshold_at_false_positive_rate(
    labels: np.ndarray, scores: np.ndarray, false_positive_rate: float
) -> float:
    """Threshold that finds the most tumors without exceeding a false-positive rate.

    Choose it on clean validation patches, then keep it fixed for changed
    images and for the test set.

    Args:
        labels: 1 for tumor, 0 otherwise.
        scores: One score per patch; higher means more likely tumor.
        false_positive_rate: Largest allowed share of normal patches flagged.

    Returns:
        The score at or above which a patch is called tumor.
    """
    rates, true_positive_rate, thresholds = roc_curve(labels, scores)
    allowed = rates <= false_positive_rate
    return float(thresholds[allowed][np.argmax(true_positive_rate[allowed])])


def evaluate_scores(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Compute ranking and thresholded metrics for one split.

    Args:
        labels: 1 for tumor, 0 otherwise.
        scores: One score per patch; higher means more likely tumor.
        threshold: Score at or above which a patch is called tumor.

    Returns:
        Accuracy, ROC-AUC, sensitivity at each rate in FALSE_POSITIVE_RATES,
        the confusion matrix [[TN, FP], [FN, TP]], false positives, and misses.
    """
    predicted = (scores >= threshold).astype(int)
    matrix = confusion_matrix(labels, predicted)
    sensitivities = {
        f"sensitivity_at_{rate:.0%}_fpr": sensitivity_at_false_positive_rate(
            labels, scores, rate
        )
        for rate in FALSE_POSITIVE_RATES
    }
    return {
        "accuracy": float((predicted == labels).mean()),
        "roc_auc": float(roc_auc_score(labels, scores)),
        **sensitivities,
        "threshold": threshold,
        "confusion_matrix": matrix.tolist(),
        "false_positives": int(matrix[0, 1]),
        "misses": int(matrix[1, 0]),
    }


def save_results(run_name: str, config: dict, metrics: dict) -> None:
    """Write a run's settings and metrics to results/<run_name>.yaml.

    Args:
        run_name: Name of the run, e.g. "center_hematoxylin_rule".
        config: Every setting the run used, including its seed.
        metrics: Metrics keyed by split name, e.g. "valid".
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    results = {"run": run_name, "config": config, "metrics": metrics}
    (RESULTS_DIR / f"{run_name}.yaml").write_text(
        yaml.safe_dump(results, sort_keys=False)
    )


def load_results(run_name: str) -> dict:
    """Read a run's settings and metrics from results/<run_name>.yaml.

    Args:
        run_name: Name of the run, e.g. "plateau_seed_42".

    Returns:
        The run, config, and metrics saved by save_results.
    """
    return yaml.safe_load((RESULTS_DIR / f"{run_name}.yaml").read_text())


def summarize_run(run_name: str) -> dict:
    """Key validation results of one CNN training run.

    Args:
        run_name: Name of the run, e.g. "plateau_seed_42".

    Returns:
        The run name, best epoch, its validation loss, train and validation
        ROC-AUC, and validation sensitivity at a 5% false-positive rate.
    """
    metrics = load_results(run_name)["metrics"]
    best = min(metrics["history"], key=lambda row: row["valid_loss"])
    return {
        "run": run_name,
        "best epoch": best["epoch"],
        "valid loss": best["valid_loss"],
        "train ROC-AUC": metrics["train"]["roc_auc"],
        "valid ROC-AUC": metrics["valid"]["roc_auc"],
        "sensitivity at 5% FPR": metrics["valid"]["sensitivity_at_5%_fpr"],
    }


def summarize_runs(groups: dict[str, list[str]]) -> pd.DataFrame:
    """Mean and standard deviation over seeds for each configuration.

    Args:
        groups: Configuration name to the run names of its seeds.

    Returns:
        One row per configuration, with "<metric> mean" and "<metric> std"
        columns for each metric from summarize_run.
    """
    rows = {}
    for config_name, run_names in groups.items():
        runs = pd.DataFrame([summarize_run(name) for name in run_names])
        statistics = runs.drop(columns="run").agg(["mean", "std"])
        rows[config_name] = {
            f"{metric} {statistic}": value
            for metric, column in statistics.items()
            for statistic, value in column.items()
        }
    return pd.DataFrame.from_dict(rows, orient="index")
