"""Run the fixed experiment list and write reports/experiments.json. Never reads test rows.

    python src/experiments.py
"""
import json
import time

import numpy as np

from evaluate import (
    PRECISION_FLOOR, failure_score, metrics, recall_gain_interval, tune_threshold,
)
from preprocess import REPORT_DIR, load_data, split_data, time_split
from train import fit

# The rule was fixed before any experiment ran
MIN_GAIN = 0.03
TIE = 0.01
EXPERIMENTS = [
    ("E1", "scout"), ("E1", "vanguard"), ("E2", "scout_balanced"),
    ("E3", "vanguard_balanced"), ("E4", "hgb"),
]
SIMPLER = {"scout": 0, "scout_balanced": 0, "vanguard": 1, "vanguard_balanced": 1, "hgb": 2}


def choose(results):
    """Highest failed recall above the precision floor, then PR-AUC, then simplicity."""
    allowed = [r for r in results if r["failed_precision"] >= PRECISION_FLOOR]
    if not allowed:
        return None
    top = max(r["failed_recall"] for r in allowed)
    tied = [r for r in allowed if top - r["failed_recall"] <= TIE]
    return max(tied, key=lambda r: (round(r["failed_pr_auc"], 4), -SIMPLER[r["model"]]))


def main():
    X, y = load_data()
    rows = split_data(X, y)
    Xt, yt, Xv, yv = X.loc[rows["train"]], y.loc[rows["train"]], X.loc[rows["val"]], y.loc[rows["val"]]

    results, scores = [], {}
    for code, name in EXPERIMENTS:
        model, seconds = fit(name, Xt, yt)
        start = time.perf_counter()
        scores[name] = failure_score(model, Xv)
        seconds_predict = time.perf_counter() - start
        tuned = tune_threshold(yv, scores[name])
        for kind, threshold in (("0.5", 0.5), ("tuned", tuned)):
            if threshold is None:
                print(code, name, kind, "no threshold meets the floor", flush=True)
                continue
            r = {"experiment": code, "model": name, "kind": kind,
                 "fit_seconds": round(seconds, 1), "predict_seconds": round(seconds_predict, 2)}
            r.update(metrics(yv, scores[name], threshold))
            results.append(r)
            print(code, name, kind, {k: round(r[k], 4) for k in
                  ("threshold", "accuracy", "failed_recall", "failed_precision", "failed_f1", "failed_pr_auc")}, flush=True)

    winner = choose(results)
    reference = next(r for r in results if r["model"] == "vanguard" and r["kind"] == "0.5")
    predicted = lambda r: np.where(scores[r["model"]] >= r["threshold"], 0, 1)
    gain, interval = recall_gain_interval(yv, predicted(winner), predicted(reference))
    meaningful = gain >= MIN_GAIN and interval[0] > 0
    print("WINNER", winner["model"], winner["kind"], "gain", round(gain, 4), "interval", interval, "meaningful", meaningful)

    # E5: time check, without the seed-42 test rows
    parts = time_split(X, rows["trainval"])
    time_results = []
    for name in dict.fromkeys(["vanguard", winner["model"]]):
        model, seconds = fit(name, X.loc[parts["train"]], y.loc[parts["train"]])
        tuned = tune_threshold(y.loc[parts["val"]], failure_score(model, X.loc[parts["val"]]))
        late = failure_score(model, X.loc[parts["check"]])
        for kind, threshold in (("0.5", 0.5), ("tuned on 2014", tuned)):
            if threshold is None:
                continue
            r = {"model": name, "kind": kind, **metrics(y.loc[parts["check"]], late, threshold)}
            time_results.append(r)
            print("E5", name, kind, {k: round(r[k], 4) for k in ("threshold", "baseline_accuracy", "accuracy",
                  "failed_recall", "failed_precision", "failed_f1", "failed_pr_auc")}, flush=True)

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "experiments.json").write_text(json.dumps({
        "precision_floor": PRECISION_FLOOR, "minimum_gain": MIN_GAIN, "tie": TIE,
        "rows": {k: len(v) for k, v in rows.items()}, "time_rows": {k: len(v) for k, v in parts.items()},
        "results": results, "winner": {"model": winner["model"], "kind": winner["kind"]},
        "gain_over_vanguard": gain, "gain_interval_95": interval, "meaningful": bool(meaningful),
        "time_check": time_results,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
