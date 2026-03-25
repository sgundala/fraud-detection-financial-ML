"""Model evaluation — precision-recall focused metrics for imbalanced data."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Find the threshold that maximises F1-score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1s = 2 * precisions * recalls / np.maximum(precisions + recalls, 1e-8)
    best_idx = np.argmax(f1s[:-1])  # last entry is sentinel
    return float(thresholds[best_idx])


def full_evaluation(y_true: np.ndarray, y_proba: np.ndarray, threshold: float | None = None):
    """Print metrics and plot PR curve. Returns the chosen threshold."""
    if threshold is None:
        threshold = find_best_threshold(y_true, y_proba)

    y_pred = (y_proba >= threshold).astype(int)

    print(f"Decision threshold: {threshold:.3f}")
    print(f"PR-AUC: {average_precision_score(y_true, y_proba):.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=["Legit", "Fraud"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Threshold sensitivity
    print("\n--- Threshold sensitivity ---")
    print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        preds = (y_proba >= t).astype(int)
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        print(f"{t:>10.1f} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f}")

    # PR curve plot
    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recalls, precisions, color="crimson", lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.set_xlim([0, 1.05])
    ax.set_ylim([0, 1.05])
    ax.axhline(y=y_true.mean(), color="gray", linestyle="--", label="Baseline (prevalence)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("models/pr_curve.png", dpi=150)
    plt.close()
    print("PR curve saved to models/pr_curve.png")

    return threshold
