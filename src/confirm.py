"""Follow-up test: HistGradientBoosting vs Vanguard on the sealed test rows. Runs once.

Rule (written before the run):
  - Both models are fitted on the training rows (seed 42).
  - Each uses the threshold already tuned on validation for 0.50 failed-attack precision.
    The thresholds come from reports/experiments.json and are not changed here.
  - HGB passes only if its failed-attack recall on the test rows is at least 0.03 higher
    than Vanguard's, with a paired bootstrap 95% interval above zero.
  - If either model's precision falls below 0.50 on the test rows, that is reported as a miss.
  - The result is published whether HGB passes or not.
"""
import json
from datetime import datetime

import numpy as np

from evaluate import PRECISION_FLOOR, failure_score, metrics, recall_gain_interval, save_confusion_image, show
from preprocess import REPORT_DIR, load_data, split_data
from train import fit

OUTPUT = REPORT_DIR / "confirmation.json"
MIN_GAIN = 0.03


def main():
    if OUTPUT.exists():
        raise SystemExit("reports/confirmation.json exists: the test rows were already used")

    past = json.loads((REPORT_DIR / "experiments.json").read_text(encoding="utf-8"))["results"]
    thresholds = {r["model"]: r["threshold"] for r in past if r["kind"] == "tuned"}

    X, y = load_data()
    rows = split_data(X, y)
    Xt, yt = X.loc[rows["test"]], y.loc[rows["test"]]
    results, predicted = {}, {}
    for name in ("vanguard", "hgb"):
        model, _ = fit(name, X.loc[rows["train"]], y.loc[rows["train"]])
        score = failure_score(model, Xt)
        predicted[name] = np.where(score >= thresholds[name], 0, 1)
        results[name] = metrics(yt, score, thresholds[name])
        show(f"{name} on test", results[name])
        save_confusion_image(results[name], f"{name}, tuned threshold, test rows", REPORT_DIR / f"cm_{name}_test.png")

    gain, interval = recall_gain_interval(yt, predicted["hgb"], predicted["vanguard"])
    passed = gain >= MIN_GAIN and interval[0] > 0
    floor_missed = [n for n, r in results.items() if r["failed_precision"] < PRECISION_FLOOR]
    OUTPUT.write_text(json.dumps({
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "results": results, "recall_gain": gain, "gain_interval_95": interval,
        "passed": bool(passed), "below_precision_floor": floor_missed,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"gain {gain:+.4f} interval {interval} passed {passed} below floor {floor_missed}")


if __name__ == "__main__":
    main()
