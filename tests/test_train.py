"""Training, saving and the run-once test."""
import sys

import joblib
import numpy as np
import pytest

import confirm
import preprocess as pp
import train


@pytest.mark.parametrize("name", train.MODEL_NAMES)
def test_every_model_fits_and_predicts(name, data):
    X, y = data
    model, seconds = train.fit(name, X, y)
    chances = model.predict_proba(X)
    assert chances.shape == (60, 2) and np.allclose(chances.sum(axis=1), 1)
    assert list(model.classes_) == [0, 1] and seconds >= 0


@pytest.mark.parametrize("name", train.MODEL_NAMES)
def test_training_is_repeatable(name, data):
    X, y = data
    a, b = train.fit(name, X, y)[0], train.fit(name, X, y)[0]
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


def test_saved_model_loads_predicts_and_has_computed_metadata(data, tmp_path, monkeypatch):
    X, y = data
    monkeypatch.setattr(train, "load_data", lambda: (X, y))
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "model")
    monkeypatch.setattr(sys, "argv", ["train.py", "--model", "vanguard"])
    train.main()

    saved = joblib.load(tmp_path / "model" / "v2_vanguard.joblib")
    meta = saved["metadata"]
    assert set(saved["model"].predict(X)) <= {0, 1}
    assert meta["features"] == pp.FEATURES and meta["fit_rows"] == 36
    assert meta["trained_at"] >= "2026" and meta["threshold"] == 0.5

    val = pp.split_data(X, y)["val"]
    accuracy = (saved["model"].predict(X.loc[val]) == y.loc[val]).mean()
    assert meta["validation_metrics"]["accuracy"] == pytest.approx(accuracy)


def test_lock_and_tune_cannot_be_combined(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--model", "scout", "--lock", "--tune"])
    with pytest.raises(SystemExit):
        train.main()


def test_confirmation_refuses_to_run_twice(tmp_path, monkeypatch):
    done = tmp_path / "confirmation.json"
    done.write_text("{}")
    monkeypatch.setattr(confirm, "OUTPUT", done)
    with pytest.raises(SystemExit, match="already used"):
        confirm.main()
