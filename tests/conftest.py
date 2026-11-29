"""Shared fixtures. All data here is fake: 60 made-up rows, never the GTD."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def make_raw(n=60, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({
        "iyear": rng.integers(1970, 2018, n),
        "imonth": rng.integers(1, 13, n),
        "region_txt": rng.choice(["Region A", "Region B"], n),
        "attacktype1_txt": rng.choice(["Attack A", "Attack B", "Attack C"], n),
        "weaptype1_txt": rng.choice(["Weapon A", "Weapon B"], n),
        "natlty1_txt": rng.choice(["Nation A", "Nation B", "Nation C"], n),
        "targtype1_txt": rng.choice(["Military", "Other"], n),
        "success": [0, 1, 1] * (n // 3),
    })
    raw["natlty1_txt"] = raw["natlty1_txt"].astype(object)
    raw.loc[0, "natlty1_txt"] = None  # the real data has missing nationalities
    return raw


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture
def data(raw):
    import preprocess
    return preprocess.prepare(raw)
