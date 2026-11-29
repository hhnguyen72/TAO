"""The Streamlit app, run on fake data and tiny models."""
import shutil
import sys

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import preprocess as pp
import train
from conftest import ROOT, make_raw

FILES = ["lg", "rfc", "bm"]
TRAIN_HGB = "Model file not found: run python src/train.py --model hgb --tune first"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A copy of src/ with fake data and one tiny model saved under each name."""
    for folder in ("data", "model"):
        (tmp_path / folder).mkdir()
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    raw = make_raw()
    raw.to_csv(tmp_path / "data" / "globalterrorismdb_0718dist.csv", index=False)
    X, y = pp.prepare(raw)
    model = train.fit("scout", X, y)[0]
    table = pd.DataFrame({"Feature": ["Year"], "Coefficient": [1.0]})
    for name in FILES:
        joblib.dump({"model": model, "coefficients": table, "metadata": {}},
                    tmp_path / "model" / f"{name}_terrorist_success_rate.joblib")

    hgb = train.fit("hgb", X, y)[0]
    joblib.dump({"model": hgb, "metadata": {"threshold": 0.3}}, tmp_path / "model" / "v2_hgb.joblib")

    import streamlit as st
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.delitem(sys.modules, "streamlit_script", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    yield tmp_path
    sys.modules.pop("streamlit_script", None)


def run(folder, script="app.py"):
    return AppTest.from_file(str(folder / "src" / script), default_timeout=60).run()


def predictions(at):
    return [m.value for m in at.markdown if "Likely to" in m.value]


def test_app_shows_four_predictions(app):
    at = run(app)
    assert not at.exception and len(predictions(at)) == 4
    assert any("of 4" in m.value for m in at.markdown)


def test_every_model_says_what_it_is_good_and_bad_at(app):
    at = run(app)
    text = " ".join(c.value for c in at.caption)
    assert text.count("Good at:") == 4 and text.count("Bad at:") == 4


def test_saved_threshold_decides_the_prediction(app, monkeypatch):
    import numpy as np
    from streamlit_script import predict_classes

    class Fake:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.array([[0.35, 0.65], [0.25, 0.75]])

        def predict(self, X):
            return np.array([1, 1])

    assert list(predict_classes({"model": Fake(), "metadata": {"threshold": 0.3}}, None)) == [0, 1]
    assert list(predict_classes({"model": Fake(), "metadata": {}}, None)) == [1, 1]


def test_missing_v2_model_says_how_to_train_it(app):
    (app / "model" / "v2_hgb.joblib").unlink()
    at = run(app)
    assert not at.exception and len(predictions(at)) == 3
    assert [e.value for e in at.error] == [TRAIN_HGB]


def test_input_builder_gives_the_seven_expected_columns(app):
    (app / "src" / "probe.py").write_text(
        "import streamlit as st\n"
        "from streamlit_script import input_data_sl, input_options, loading_df\n"
        "row = input_data_sl(input_options(loading_df()))\n"
        "st.text(','.join(row.columns) + '|' + str(len(row)))\n", encoding="utf-8")
    at = run(app, "probe.py")
    assert not at.exception
    assert at.text[0].value == ",".join(pp.FEATURES) + "|1"


def test_missing_model_shows_a_message(app):
    (app / "model" / "bm_terrorist_success_rate.joblib").unlink()
    at = run(app)
    assert not at.exception and len(predictions(at)) == 3
    assert [e.value for e in at.error] == ["Model file not found: run notebooks/eda.ipynb first"]


def test_missing_dataset_shows_a_message(app):
    (app / "data" / "globalterrorismdb_0718dist.csv").unlink()
    at = run(app)
    assert not at.exception and "Dataset not found" in at.error[0].value


def test_app_runs_from_any_folder(app, monkeypatch, tmp_path_factory):
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    assert not run(app).exception


def test_randomizer_modes_give_valid_inputs(app):
    at = run(app)
    for mode in at.radio[0].options:
        at.radio[0].set_value(mode).run()
        for _ in range(3):
            next(b for b in at.button if "Randomize" in b.label).click().run()
            assert not at.exception and 1970 <= at.slider[0].value <= 2017
            assert len(predictions(at)) == 4


def test_recorded_outcome_disappears_after_an_edit(app):
    at = run(app)
    at.radio[0].set_value("Balanced real incidents").run()
    next(b for b in at.button if "Randomize" in b.label).click().run()
    assert len(at.info) == 1
    at.slider[0].set_value(1970 if at.slider[0].value != 1970 else 1971).run()
    assert len(at.info) == 0
