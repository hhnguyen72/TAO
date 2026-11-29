"""Functions for the TRA app: load data and models, collect inputs, predict, display."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

# ---------- Settings ----------
# Paths are built from this file's location, so the app runs from any folder
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "globalterrorismdb_0718dist.csv"
MODEL_DIR = REPO_ROOT / "model"

TARGET = "success"
FEATURES = ["Year", "Month", "Region", "Attack_Type", "Weapon_Type", "ismilitary", "Nationality"]
YEAR_MIN, YEAR_MAX = 1970, 2017
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

NOTEBOOK = "run notebooks/eda.ipynb first"
MODELS = {
    "Scout": {
        "type": "Logistic Regression",
        "file": "lg_terrorist_success_rate.joblib",
        "table": "Coefficients",
        "how_to_train": NOTEBOOK,
        "good": "few false failure alarms (precision 0.65 on failed attacks).",
        "bad": "it finds only 7% of failed attacks.",
    },
    "Vanguard": {
        "type": "Random Forest",
        "file": "rfc_terrorist_success_rate.joblib",
        "table": "Feature importances",
        "how_to_train": NOTEBOOK,
        "good": "it finds about 25% of failed attacks.",
        "bad": "about half of its failure alarms are wrong, and it leans on Year and Month.",
    },
    "Nova": {
        "type": "Tuned Random Forest",
        "file": "bm_terrorist_success_rate.joblib",
        "table": "Feature importances",
        "how_to_train": NOTEBOOK,
        "good": "it finds about 26% of failed attacks.",
        "bad": "tuning did not beat Vanguard's accuracy, and it was scored on the majority class.",
    },
    "HGB": {
        "type": "Gradient Boosting (v2)",
        "file": "v2_hgb.joblib",
        "table": None,
        "how_to_train": "run python src/train.py --model hgb --tune first",
        "good": "it finds 28% of failed attacks at 0.54 precision, the highest F1 of the four.",
        "bad": "it still misses 72% of failed attacks, and it has no feature table.",
    },
}

# Randomizer modes
VARIED = "Varied predictions"
BALANCED = "Balanced real incidents"
ANY_COMBINATION = "Any combination"
RANDOM_MODES = {
    VARIED: "Real incidents, chosen so about half have at least one model predicting failure. "
            "This is a demo mix, not how often attacks fail.",
    BALANCED: "Real incidents, chosen so about half actually failed.",
    ANY_COMBINATION: "Every input is picked independently. The combination may be unrealistic.",
}


# ---------- Data ----------
@st.cache_data
def loading_df():
    """Load the GTD CSV and keep the columns the models use."""
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Rename columns for ML use
    df = df.rename(columns={
        'iyear': 'Year',
        'imonth': 'Month',
        'region_txt': 'Region',
        'attacktype1_txt': 'Attack_Type',
        'weaptype1_txt': 'Weapon_Type',
        'natlty1_txt': 'Nationality'
    })

    # Military target mapping (do this before selecting columns)
    df['ismilitary'] = (df['targtype1_txt'] == 'Military').astype(int)
    return df[FEATURES + [TARGET]]


@st.cache_data
def held_out_incidents(df):
    """Incidents in the notebook's test split, so the models did not train on these rows."""
    _, test_index = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    test = df.loc[test_index]
    # The app has no input for an unknown month or nationality
    return test[(test['Month'] > 0) & test['Nationality'].notna()]


def input_options(df):
    """Sorted choices for each dropdown."""
    columns = ["Region", "Attack_Type", "Weapon_Type", "Nationality"]
    return {col: sorted(df[col].dropna().unique()) for col in columns}


# ---------- Models ----------
@st.cache_resource
def load_model(model_path, modified_time):
    # modified_time is part of the cache key, so a retrained file is reloaded
    return joblib.load(model_path)


def load_available_models():
    """Return {name: saved model}, with None when the file is missing."""
    loaded = {}
    for name, info in MODELS.items():
        path = MODEL_DIR / info["file"]
        loaded[name] = load_model(path, path.stat().st_mtime) if path.exists() else None
    return loaded


def predict_classes(saved_model, inputs):
    """Predicted classes. Models with a saved threshold predict failure at or above it."""
    model = saved_model['model']
    threshold = saved_model['metadata'].get('threshold')
    if threshold is None:
        return model.predict(inputs)
    failure = model.predict_proba(inputs)[:, list(model.classes_).index(0)]
    return np.where(failure >= threshold, 0, 1)


def predict_w_model(saved_model, input_df):
    """Return the predicted class (1 = success, 0 = failure) and its confidence score."""
    model = saved_model['model']
    prediction = int(predict_classes(saved_model, input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    confidence = probabilities[list(model.classes_).index(prediction)]
    return prediction, float(confidence)


# ---------- Randomizer ----------
def set_inputs(values):
    """Copy a {feature: value} set into the input widgets."""
    st.session_state["Year"] = int(values["Year"])
    st.session_state["Month"] = int(values["Month"])
    st.session_state["ismilitary"] = bool(values["ismilitary"])
    for col in ["Region", "Attack_Type", "Weapon_Type", "Nationality"]:
        st.session_state[col] = str(values[col])


def pick_varied_incident(incidents, saved_models):
    """Pick an incident so about half the draws have a model predicting failure."""
    sample = incidents.sample(min(400, len(incidents)))
    predicts_failure = np.zeros(len(sample), dtype=bool)
    for saved in saved_models.values():
        if saved is not None:
            predicts_failure |= predict_classes(saved, sample[FEATURES]) == 0

    wanted = sample[predicts_failure == (np.random.random() < 0.5)]
    if wanted.empty:
        wanted = sample
    return wanted.sample(1).iloc[0]


def randomize_inputs(incidents, options, saved_models):
    """Button callback: fill every input using the selected randomizer mode."""
    mode = st.session_state["random_mode"]

    if mode == ANY_COMBINATION:
        values = {col: np.random.choice(choices) for col, choices in options.items()}
        values["Year"] = np.random.randint(YEAR_MIN, YEAR_MAX + 1)
        values["Month"] = np.random.randint(1, 13)
        values["ismilitary"] = np.random.randint(0, 2)
        st.session_state["recorded"] = None
    else:
        if mode == BALANCED:
            outcome = np.random.randint(0, 2)
            values = incidents[incidents[TARGET] == outcome].sample(1).iloc[0]
        else:
            values = pick_varied_incident(incidents, saved_models)
        st.session_state["recorded"] = {
            "inputs": {col: values[col] for col in FEATURES},
            "outcome": int(values[TARGET]),
        }

    set_inputs(values)


# ---------- Display ----------
def show_randomizer(incidents, options, saved_models):
    """Randomizer mode, button and an explanation of the mode."""
    mode = st.radio("Randomizer mode", list(RANDOM_MODES), horizontal=True, key="random_mode")
    st.button(
        "🎲 Randomize inputs",
        on_click=randomize_inputs,
        args=(incidents, options, saved_models),
    )
    st.caption(RANDOM_MODES[mode])


def input_data_sl(options):
    """Show the input widgets and return the scenario as a one-row DataFrame."""
    # Default for the checkbox; the randomizer can overwrite it
    st.session_state.setdefault("ismilitary", True)

    temporal, operational, target = st.columns(3)

    with temporal:
        st.subheader("Temporal Context")
        year = st.slider("Year of Incident", YEAR_MIN, YEAR_MAX, key="Year")
        month = st.selectbox(
            "Month of Incident", options=list(range(1, 13)),
            format_func=lambda number: MONTHS[number - 1], key="Month"
        )

    with operational:
        st.subheader("Operational Characteristics")
        region = st.selectbox("Region of Incident", options=options["Region"], key="Region")
        attack_type = st.selectbox("Attack Method", options=options["Attack_Type"], key="Attack_Type")
        weapon_type = st.selectbox("Weapon Used", options=options["Weapon_Type"], key="Weapon_Type")

    with target:
        st.subheader("Target Profile")
        st.markdown("<br>", unsafe_allow_html=True)
        is_military = st.checkbox("Target is Military Personnel", key="ismilitary")
        nationality = st.selectbox("Target Nationality", options=options["Nationality"], key="Nationality")

    return pd.DataFrame([{
        'Year': year,
        'Month': month,
        'Region': region,
        'Attack_Type': attack_type,
        'Weapon_Type': weapon_type,
        'ismilitary': int(is_military),
        'Nationality': nationality
    }])[FEATURES]


def show_recorded_outcome(input_df):
    """Show what happened, if the inputs still match the randomly picked real incident."""
    recorded = st.session_state.get("recorded")
    if recorded and input_df.iloc[0].to_dict() == recorded["inputs"]:
        result = "succeeded" if recorded["outcome"] == 1 else "failed"
        st.info(f"Recorded outcome of this real incident: the attack **{result}**.")


def show_prediction(name, saved_model, input_df):
    """Show one model's prediction and feature table. Returns the prediction, or None."""
    info = MODELS[name]
    st.subheader(name)
    st.caption(info["type"])

    if saved_model is None:
        st.error(f"Model file not found: {info['how_to_train']}")
        return None

    prediction, confidence = predict_w_model(saved_model, input_df)
    if prediction == 1:
        text, color, symbol = "Likely to succeed", "#1f77b4", "✅"  # blue
    else:
        text, color, symbol = "Likely to fail", "#ff7f0e", "❌"  # orange
    st.markdown(
        f"<span style='color:{color}; font-weight:bold'>{symbol} {text} "
        f"({confidence * 100:.2f}% Confidence)</span>",
        unsafe_allow_html=True
    )

    threshold = saved_model['metadata'].get('threshold')
    if threshold is not None:
        st.caption(f"Predicts failure when its failure score is at least {threshold:.2f}, so confidence can be below 50%.")
    st.caption(f"**Good at:** {info['good']}")
    st.caption(f"**Bad at:** {info['bad']}")

    if info["table"]:
        with st.expander(info["table"]):
            st.dataframe(saved_model['coefficients'], width="stretch", hide_index=True)
    return prediction


def show_all_predictions(saved_models, input_df):
    """Run every model side by side and summarize how many predict success."""
    predictions = []
    for column, (name, saved) in zip(st.columns(len(saved_models)), saved_models.items()):
        with column:
            predictions.append(show_prediction(name, saved, input_df))

    ran = [p for p in predictions if p is not None]
    if ran:
        st.write(f"**{sum(ran)} of {len(ran)}** models predict success.")


def show_dataset(df):
    """Dataset tab."""
    st.title("Dataset")
    source, cleaned, limits = st.columns(3)

    with source:
        st.subheader("Source & References")
        st.markdown(
            "**Authors:** The Study of Terrorism and Responses to Terrorism (START)  \n"
            "**Dataset:** [Global Terrorism Database (GTD)](https://www.kaggle.com/datasets/START-UMD/gtd)  \n"
            "**Additional Resources:**  \n"
            "[GTD Codebook](https://www.start.umd.edu/sites/default/files/2024-10/Codebook.pdf)  \n"
            "[UMD START – GTD Portal](https://www.start.umd.edu/data-tools/GTD#Top)"
        )

    with cleaned:
        st.subheader("Cleaned Dataset")
        st.markdown(
            "- Numerical Columns: [Year, Month, ismilitary, success]  \n"
            "- Categorical Columns: [Region, Attack_Type, Weapon_Type, Nationality]  \n"
            f"- Rows, Columns After Cleaning: {df.shape}"
        )

    with limits:
        st.subheader("Dataset Scope & Limits")
        st.markdown(
            "- Historical terrorism data stops at 2017  \n"
            "- Reporting bias may lead to underreported incidents  \n"
            "- Suitable for training, pattern analysis, and baseline risk modeling for global terrorism"
        )

    st.dataframe(df)
