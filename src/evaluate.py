"""Measure a saved v2 model, with failed attacks (class 0) as the class of interest.

    python src/evaluate.py --model vanguard              (validation rows)
    python src/evaluate.py --model vanguard --split test (final report only)
"""
import argparse

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    precision_recall_curve, precision_recall_fscore_support,
)

from preprocess import MODEL_DIR, REPORT_DIR, load_data, split_data

PRECISION_FLOOR = 0.50


def failure_score(model, X):
    """The model's probability that each attack failed."""
    return model.predict_proba(X)[:, list(model.classes_).index(0)]


def tune_threshold(y, score, floor=PRECISION_FLOOR):
    """Threshold with the highest failed-attack recall whose precision meets the floor."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y) == 0, score)
    allowed = precision[:-1] >= floor
    if not allowed.any():
        return None
    best = recall[:-1][allowed].max()
    return float(thresholds[allowed & (recall[:-1] == best)].max())


def metrics(y, score, threshold=0.5):
    y = np.asarray(y)
    predicted = np.where(score >= threshold, 0, 1)
    p, r, f, _ = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=0)
    return {
        "threshold": float(threshold),
        "baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
        "accuracy": float(accuracy_score(y, predicted)),
        "failed_precision": float(p[0]), "failed_recall": float(r[0]), "failed_f1": float(f[0]),
        "success_precision": float(p[1]), "success_recall": float(r[1]), "success_f1": float(f[1]),
        "failed_pr_auc": float(average_precision_score(y == 0, score)),
        "confusion": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def recall_gain_interval(y, predicted_new, predicted_old, n=2000, seed=42):
    """Bootstrap 95% interval for the gain in failed-attack recall on the same rows."""
    failed = np.asarray(y) == 0
    gain = (predicted_new[failed] == 0).astype(int) - (predicted_old[failed] == 0).astype(int)
    rng = np.random.default_rng(seed)
    means = [rng.choice(gain, gain.size).mean() for _ in range(n)]
    return float(gain.mean()), [float(v) for v in np.percentile(means, [2.5, 97.5])]


def save_confusion_image(result, title, path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.array(result["confusion"]), display_labels=["Failed", "Successful"]).plot(
        cmap="Blues", ax=ax, values_format="d")
    ax.set_title(title)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show(name, result):
    print(f"{name} (threshold {result['threshold']:.4f})")
    print(f"  accuracy {result['accuracy']:.4f}   majority baseline {result['baseline_accuracy']:.4f}")
    for c in ("failed", "success"):
        print(f"  {c:<8} precision {result[c + '_precision']:.4f}  recall {result[c + '_recall']:.4f}  f1 {result[c + '_f1']:.4f}")
    print(f"  failed PR-AUC {result['failed_pr_auc']:.4f}   confusion {result['confusion']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    saved = joblib.load(MODEL_DIR / f"v2_{args.model}.joblib")
    X, y = load_data()
    rows = split_data(X, y)[args.split]
    result = metrics(y.loc[rows], failure_score(saved["model"], X.loc[rows]), saved["metadata"]["threshold"])
    show(f"{args.model} on {args.split}", result)
    path = REPORT_DIR / f"cm_{args.model}_{args.split}.png"
    save_confusion_image(result, f"{args.model} on the {args.split} rows", path)
    print(f"saved reports/{path.name}")


if __name__ == "__main__":
    main()
