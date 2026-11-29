"""Metrics, threshold tuning and the model selection rule."""
import numpy as np
import pytest

import evaluate
import experiments


def test_metrics_on_a_known_answer():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    score = np.array([.9, .8, .2, .1, .7, .1, .1, .1, .1, .1])  # score = chance of failure
    r = evaluate.metrics(y, score, 0.5)
    assert r["confusion"] == [[2, 2], [1, 5]]
    assert r["failed_recall"] == 0.5 and r["failed_precision"] == pytest.approx(2 / 3)
    assert r["accuracy"] == pytest.approx(0.7) and r["baseline_accuracy"] == pytest.approx(0.6)


def test_tuned_threshold_meets_the_floor_with_the_best_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    score = np.clip(0.5 * (y == 0) + rng.normal(0.3, 0.25, 500), 0, 1)
    t = evaluate.tune_threshold(y, score, floor=0.8)
    best = evaluate.metrics(y, score, t)
    assert best["failed_precision"] >= 0.8
    for other in np.unique(score):
        r = evaluate.metrics(y, score, other)
        assert r["failed_precision"] < 0.8 or r["failed_recall"] <= best["failed_recall"] + 1e-9


def test_no_threshold_when_the_floor_is_impossible():
    y = np.array([0, 1, 1, 1])
    assert evaluate.tune_threshold(y, np.array([.1, .9, .8, .7]), floor=0.9) is None


def test_failure_score_uses_class_zero():
    class Fake:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.array([[0.2, 0.8]])

    assert evaluate.failure_score(Fake(), None)[0] == 0.2


def test_recall_gain_interval():
    y = np.array([0] * 100 + [1] * 100)
    old = np.ones(200, dtype=int)
    new = old.copy()
    new[:40] = 0  # catches 40 of 100 failed attacks, old caught none
    gain, (low, high) = evaluate.recall_gain_interval(y, new, old, n=500)
    assert gain == pytest.approx(0.4) and 0 < low < gain < high
    assert evaluate.recall_gain_interval(y, old, old, n=50)[0] == 0


def candidate(model, recall, precision, auc=0.3):
    return {"model": model, "failed_recall": recall, "failed_precision": precision, "failed_pr_auc": auc}


def test_rule_drops_models_below_the_precision_floor():
    picked = experiments.choose([candidate("scout", 0.9, 0.2), candidate("vanguard", 0.3, 0.5)])
    assert picked["model"] == "vanguard"


def test_rule_takes_highest_recall_then_pr_auc_then_simplicity():
    assert experiments.choose([candidate("scout", 0.2, 0.6), candidate("hgb", 0.3, 0.6)])["model"] == "hgb"
    assert experiments.choose([candidate("scout", 0.300, 0.6, 0.5), candidate("hgb", 0.305, 0.6, 0.4)])["model"] == "scout"
    assert experiments.choose([candidate("hgb", 0.3, 0.6), candidate("vanguard", 0.3, 0.6)])["model"] == "vanguard"


def test_rule_can_pick_nothing():
    assert experiments.choose([candidate("scout", 0.9, 0.2)]) is None
