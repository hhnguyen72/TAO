"""Features, preprocessing and splits."""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

import preprocess as pp


def test_prepare_gives_seven_features_and_target(raw):
    X, y = pp.prepare(raw)
    assert list(X.columns) == pp.FEATURES and len(X.columns) == 7
    assert set(X["ismilitary"].unique()) <= {0, 1}
    assert (X["ismilitary"] == (raw["targtype1_txt"] == "Military")).all()
    assert list(y) == list(raw["success"])


def test_prepare_does_not_change_its_input(raw):
    before = raw.copy()
    pp.prepare(raw)
    assert raw.equals(before)


def test_onehot_output_shape_and_no_missing(data):
    X, _ = data
    out = pp.onehot_preprocessor().fit_transform(X)
    # 3 numeric + 2 regions + 3 attacks + 2 weapons + 3 nations + Unknown
    assert out.shape == (60, 3 + 2 + 3 + 2 + 4)
    assert not np.isnan(out).any()
    assert out[:, :3].min() >= 0 and out[:, :3].max() <= 1


def test_ordinal_output_shape_and_unseen_is_missing(data):
    X, _ = data
    prep = pp.ordinal_preprocessor().fit(X)
    assert prep.transform(X).shape == (60, 7)
    new = X.head(1).assign(Region="Never seen")
    assert np.isnan(prep.transform(new)[0, 0])


def test_unseen_category_is_all_zeros_in_onehot(data):
    X, _ = data
    prep = pp.onehot_preprocessor().fit(X)
    names = list(prep.get_feature_names_out())
    cols = [i for i, n in enumerate(names) if "Region" in n]
    assert prep.transform(X.head(1).assign(Region="Never seen"))[0, cols].sum() == 0


def test_splits_do_not_overlap_and_cover_everything(data):
    X, y = data
    rows = pp.split_data(X, y)
    train, val, test = (set(rows[k]) for k in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(X.index)
    assert set(rows["trainval"]) == train | val


def test_splits_are_stratified_and_repeatable(data):
    X, y = data
    rows = pp.split_data(X, y)
    for k in ("train", "val", "test"):
        assert (y.loc[rows[k]] == 0).mean() == pytest.approx(1 / 3, abs=0.05)
    again = pp.split_data(X, y)
    assert all(list(rows[k]) == list(again[k]) for k in rows)


def test_test_rows_match_the_notebook_split(data):
    X, y = data
    _, expected, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    assert set(pp.split_data(X, y)["test"]) == set(expected.index)


def test_no_leakage_from_held_out_rows(data):
    """What is learned from training rows must not depend on the other rows."""
    X, y = data
    train = pp.split_data(X, y)["train"]
    other = X.index.difference(train)
    changed = X.copy()
    changed.loc[other, "Year"] = 3000
    changed.loc[other, "Nationality"] = "Only outside training"
    a = pp.onehot_preprocessor().fit(X.loc[train])
    b = pp.onehot_preprocessor().fit(changed.loc[train])
    assert list(a.get_feature_names_out()) == list(b.get_feature_names_out())
    assert not any("Only outside" in n for n in b.get_feature_names_out())
    assert np.array_equal(a.transform(X.loc[train]), b.transform(X.loc[train]))


def test_time_split_uses_only_given_rows_and_is_in_order(data):
    X, y = data
    rows = pp.split_data(X, y)
    parts = pp.time_split(X, rows["trainval"])
    used = set().union(*(set(p) for p in parts.values()))
    assert used == set(rows["trainval"]) and not used & set(rows["test"])
    assert (X.loc[parts["train"], "Year"] <= 2013).all()
    assert (X.loc[parts["val"], "Year"] == 2014).all()
    assert (X.loc[parts["check"], "Year"] >= 2015).all()
