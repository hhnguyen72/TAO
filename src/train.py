"""Train one model and save it with computed metadata.

    python src/train.py --model vanguard
    python src/train.py --model vanguard --tune       (tune the threshold on validation)
    python src/train.py --model vanguard --lock       (reproduce the README numbers)
"""
import argparse
import subprocess
import time
from datetime import datetime

import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from evaluate import failure_score, metrics, show, tune_threshold
from preprocess import (
    CATEGORICAL, FEATURES, MODEL_DIR, REPO_ROOT, SEED,
    load_data, onehot_preprocessor, ordinal_preprocessor, split_data,
)


def make_model(name):
    """Unfitted pipeline for a model name."""
    if name == "hgb":
        steps = ordinal_preprocessor(), HistGradientBoostingClassifier(
            categorical_features=list(range(len(CATEGORICAL))), random_state=SEED)
    else:
        steps = onehot_preprocessor(), {
            "scout": LogisticRegression(solver="saga", random_state=SEED),
            "vanguard": RandomForestClassifier(random_state=SEED),
            "scout_balanced": LogisticRegression(solver="saga", class_weight="balanced", random_state=SEED),
            "vanguard_balanced": RandomForestClassifier(class_weight="balanced", random_state=SEED),
        }[name]
    return Pipeline([("preprocess", steps[0]), ("model", steps[1])])


MODEL_NAMES = ["scout", "vanguard", "scout_balanced", "vanguard_balanced", "hgb"]


def git(*args):
    done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def fit(name, X, y):
    start = time.perf_counter()
    model = make_model(name).fit(X, y)
    return model, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--tune", action="store_true", help="tune the threshold on validation rows")
    parser.add_argument("--lock", action="store_true", help="train on 80%% and check the published test numbers")
    args = parser.parse_args()
    if args.lock and args.tune:
        parser.error("--lock uses the published 0.5 threshold, so it can't be combined with --tune")

    X, y = load_data()
    rows = split_data(X, y)
    fit_on, check_on = ("trainval", "test") if args.lock else ("train", "val")
    model, seconds = fit(args.model, X.loc[rows[fit_on]], y.loc[rows[fit_on]])

    score = failure_score(model, X.loc[rows[check_on]])
    threshold = 0.5
    if args.tune:
        threshold = tune_threshold(y.loc[rows[check_on]], score)
        if threshold is None:
            raise SystemExit("No threshold meets the precision floor")
    result = metrics(y.loc[rows[check_on]], score, threshold)
    show(f"{args.model} on {check_on}", result)

    if args.lock:
        return  # a check of published numbers, not a model to keep

    commit = git("rev-parse", "HEAD") or None
    metadata = {
        "model_name": args.model,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain")) if commit else None,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "fit_rows": len(rows[fit_on]),
        "fit_seconds": round(seconds, 1),
        "parameters": {k: repr(v) for k, v in model.named_steps["model"].get_params().items()},
        "threshold": threshold,
        "validation_metrics": result,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, MODEL_DIR / f"v2_{args.model}.joblib")
    print(f"saved model/v2_{args.model}.joblib ({seconds:.1f}s fit)")


if __name__ == "__main__":
    main()
