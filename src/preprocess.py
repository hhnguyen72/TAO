"""Shared data loading, splits and preprocessing for train.py and evaluate.py.

The steps match notebooks/eda.ipynb. Class 0 = failed attack, class 1 = success.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "globalterrorismdb_0718dist.csv"
MODEL_DIR = REPO_ROOT / "model"
REPORT_DIR = REPO_ROOT / "reports"

SEED = 42
TARGET = "success"
NUMERIC = ["Year", "Month", "ismilitary"]
CATEGORICAL = ["Region", "Attack_Type", "Weapon_Type", "Nationality"]
FEATURES = ["Year", "Month", "Region", "Attack_Type", "Weapon_Type", "ismilitary", "Nationality"]

RENAME = {
    "iyear": "Year", "imonth": "Month", "region_txt": "Region",
    "attacktype1_txt": "Attack_Type", "weaptype1_txt": "Weapon_Type",
    "natlty1_txt": "Nationality",
}


def prepare(raw):
    """Turn raw GTD rows into the 7 features and the target."""
    df = raw.rename(columns=RENAME)
    df["ismilitary"] = (df["targtype1_txt"] == "Military").astype(int)
    return df[FEATURES], df[TARGET]


def load_data(path=DATA_PATH):
    columns = list(RENAME) + ["targtype1_txt", TARGET]
    return prepare(pd.read_csv(path, usecols=columns))


def split_data(X, y):
    """Row indexes for a stratified 60/20/20 split. Test matches the notebook's test rows."""
    rest, test = train_test_split(X.index, test_size=0.2, random_state=SEED, stratify=y)
    train, val = train_test_split(rest, test_size=0.25, random_state=SEED, stratify=y.loc[rest])
    return {"train": train, "val": val, "test": test, "trainval": rest}


def time_split(X, rows):
    """Train through 2013, validate on 2014, check on 2015-2017, within the given rows."""
    year = X.loc[rows, "Year"]
    return {
        "train": year.index[year <= 2013],
        "val": year.index[year == 2014],
        "check": year.index[year >= 2015],
    }


def onehot_preprocessor():
    """The notebook's preprocessing: impute, scale, one-hot encode."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="mean")), ("scaler", MinMaxScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def ordinal_preprocessor():
    """Integer codes for models with native categorical support. Unseen values become missing."""
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=float("nan"))),
    ])
    return ColumnTransformer([("cat", categorical, CATEGORICAL), ("num", "passthrough", NUMERIC)])
