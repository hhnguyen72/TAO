"""The repo itself: setup files, README and privacy."""
import json
import re

import pytest
from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
LOCAL_PATH = re.compile("users[/" + re.escape(chr(92)) + "]+[a-z]", re.I)


def test_local_path_pattern_works():
    assert LOCAL_PATH.search("C:" + chr(92) + "Users" + chr(92) + "someone")


@pytest.mark.parametrize("package", [
    "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "joblib", "matplotlib",
    "seaborn", "plotly", "statsmodels", "streamlit", "ipykernel"])
def test_requirements_pin_every_import(package):
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(rf"^{package}==", text, re.M)


def test_readme_only_names_files_that_exist():
    names = re.findall(r"((?:notebooks|src|reports|tests)/[\w./]+\.(?:py|ipynb|md))", README)
    assert names and all((ROOT / n).exists() for n in names)


def test_readme_links_and_images_work():
    heads = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
             for h in re.findall(r"^#+ (.+?)\s*$", README, re.M)}
    assert not [a for a in re.findall(r"\]\(#([^)]+)\)", README) if a not in heads]
    assert not [i for i in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README) if not (ROOT / i).exists()]


def test_readme_runs_the_app_on_localhost():
    commands = re.findall(r"^\s*streamlit run .*$", README, re.M)
    assert commands and all("--server.address localhost" in c for c in commands)


def test_no_local_paths_in_text_files():
    files = [p for pattern in ("*.md", "*.txt", "*.yml", "src/*.py", "notebooks/*.ipynb", "reports/*.md", "reports/*.json")
             for p in ROOT.glob(pattern)]
    assert files
    assert not [p.name for p in files if LOCAL_PATH.search(p.read_text(encoding="utf-8"))]


def test_notebooks_are_valid_and_have_no_saved_errors():
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        assert not [o for c in cells for o in c.get("outputs", []) if o["output_type"] == "error"], path.name


def test_published_confirmation_matches_the_report():
    result = json.loads((ROOT / "reports/confirmation.json").read_text(encoding="utf-8"))
    report = (ROOT / "reports/experiments.md").read_text(encoding="utf-8")
    assert f"{result['recall_gain']:+.4f}" in report


def test_readme_and_model_card_match_the_test_result():
    result = json.loads((ROOT / "reports/confirmation.json").read_text(encoding="utf-8"))["results"]
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    for name in ("vanguard", "hgb"):
        caught = f"{result[name]['confusion'][0][0]:,}"
        assert caught in README and caught in card
    assert f"{result['hgb']['threshold']:.3f}" in card
    assert not LOCAL_PATH.search(card)
