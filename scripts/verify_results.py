"""Recompute the published metrics from the saved predictions and compare them.

No model is loaded and nothing is trained: the script reads the label and
prediction arrays in ``results/``, recomputes every reported metric, and checks
the values against the committed CSV tables and confusion matrices.

Usage:
    python scripts/verify_results.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
NOTEBOOK = ROOT / "notebook" / "news_classification.ipynb"

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
MODELS = {
    "distilbert": "DistilBERT",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "electra": "ELECTRA",
}
FIGURES = [
    "bar_chart.png",
    "confusion_matrices.png",
    "dataset_distribution.png",
    "efficiency.png",
    "error_by_length.png",
    "loss_curves.png",
    "per_class_f1.png",
    "prediction_examples.png",
    "text_length_accuracy.png",
    "token_length_dist.png",
]

EXPECTED_CODE_CELLS = 40
EXPECTED_SAMPLES = 1600
EXPECTED_ALL_WRONG = 76
TOLERANCE = 1e-4


class VerificationError(Exception):
    """A saved artifact is missing, malformed, or disagrees with the metrics."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def require_close(actual, expected, what):
    # Written so that a NaN on either side fails the check.
    require(
        abs(float(actual) - float(expected)) <= TOLERANCE,
        f"{what}: recomputed {actual:.6f}, saved {expected}",
    )


def check_notebook(path=NOTEBOOK):
    """Return the number of code cells after checking the notebook structure."""
    try:
        notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise VerificationError(f"cannot read notebook: {error}") from error
    code_cells = [c for c in notebook.get("cells", []) if c.get("cell_type") == "code"]
    require(
        len(code_cells) == EXPECTED_CODE_CELLS,
        f"notebook has {len(code_cells)} code cells, expected {EXPECTED_CODE_CELLS}",
    )
    return len(code_cells)


def check_figures(results_dir=RESULTS_DIR):
    """Return the number of figures after checking that each one is non-empty."""
    for name in FIGURES:
        path = Path(results_dir) / name
        require(path.is_file(), f"missing figure: {name}")
        require(path.stat().st_size > 0, f"empty figure: {name}")
    return len(FIGURES)


def load_arrays(results_dir=RESULTS_DIR):
    """Load the labels and each model's predictions, checking shape and range."""
    results_dir = Path(results_dir)
    labels = np.load(results_dir / "test_labels.npy", allow_pickle=False)
    preds = {
        key: np.load(results_dir / f"{key}_preds.npy", allow_pickle=False)
        for key in MODELS
    }
    for name, array in {"test_labels": labels, **preds}.items():
        require(
            array.shape == (EXPECTED_SAMPLES,),
            f"{name}: shape {array.shape}, expected ({EXPECTED_SAMPLES},)",
        )
        require(
            np.isin(array, range(len(CLASSES))).all(),
            f"{name}: contains values that are not class ids",
        )
    return labels, preds


def compute_metrics(labels, preds):
    """Recompute accuracy, macro-F1, per-class scores and the confusion matrix."""
    class_ids = list(range(len(CLASSES)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, labels=class_ids, zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "per_class": {
            name: {"precision": precision[i], "recall": recall[i], "f1": f1[i]}
            for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=class_ids),
    }


def count_all_wrong(labels, preds):
    """Count the samples that every model misclassified."""
    return int(np.all([p != labels for p in preds.values()], axis=0).sum())


def verify_metrics(results_dir=RESULTS_DIR):
    """Compare recomputed metrics with the saved tables; return them per model."""
    results_dir = Path(results_dir)
    labels, preds = load_arrays(results_dir)
    overall = pd.read_csv(results_dir / "metrics_table.csv").set_index("Model")
    per_class = pd.read_csv(results_dir / "per_class_metrics.csv").set_index(
        ["model", "class"]
    )
    require(
        sorted(overall.index) == sorted(MODELS.values()),
        "metrics_table.csv does not have exactly one row per model",
    )
    require(
        sorted(per_class.index) == sorted((m, c) for m in MODELS.values() for c in CLASSES),
        "per_class_metrics.csv does not have exactly one row per model and class",
    )

    recomputed = {}
    for key, name in MODELS.items():
        metrics = compute_metrics(labels, preds[key])
        require_close(
            metrics["accuracy"], overall.loc[name, "Accuracy"], f"{name} accuracy"
        )
        require_close(
            metrics["macro_f1"], overall.loc[name, "F1(macro)"], f"{name} macro-F1"
        )
        for class_name, scores in metrics["per_class"].items():
            for score, value in scores.items():
                require_close(
                    value,
                    per_class.loc[(name, class_name), score],
                    f"{name} / {class_name} {score}",
                )
        saved_cm = np.load(results_dir / f"{key}_cm.npy", allow_pickle=False)
        require(
            np.array_equal(metrics["confusion_matrix"], saved_cm),
            f"{name}: confusion matrix differs from {key}_cm.npy",
        )
        recomputed[name] = metrics

    all_wrong = count_all_wrong(labels, preds)
    require(
        all_wrong == EXPECTED_ALL_WRONG,
        f"{all_wrong} samples misclassified by all models, expected {EXPECTED_ALL_WRONG}",
    )
    return recomputed


def main():
    try:
        print(f"[ok] notebook: valid JSON, {check_notebook()} code cells")
        print(f"[ok] figures: {check_figures()} present and non-empty")
        for name, metrics in verify_metrics().items():
            print(
                f"[ok] {name:<10} accuracy={metrics['accuracy']:.4f} "
                f"macro-F1={metrics['macro_f1']:.4f} (tables and confusion matrix match)"
            )
        print(f"[ok] misclassified by all {len(MODELS)} models: {EXPECTED_ALL_WRONG} samples")
    except (VerificationError, OSError, ValueError, KeyError) as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print("All results verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
