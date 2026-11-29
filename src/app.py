"""TRA - Terrorist Risk Assessor. Run from this folder:

    streamlit run app.py --server.address localhost
"""
import streamlit as st

from streamlit_script import (
    DATA_PATH,
    held_out_incidents,
    input_data_sl,
    input_options,
    load_available_models,
    loading_df,
    show_all_predictions,
    show_dataset,
    show_randomizer,
    show_recorded_outcome,
)

st.set_page_config(
    page_title="TRA - Terrorist Risk Assessor",
    layout="wide",
    initial_sidebar_state="expanded"
)

if not DATA_PATH.exists():
    st.error(f"Dataset not found: save the GTD CSV as data/{DATA_PATH.name}")
    st.stop()

df = loading_df()
options = input_options(df)
incidents = held_out_incidents(df)
saved_models = load_available_models()

model_tab, dataset_tab = st.tabs(["Model", "Dataset"])

with model_tab:
    st.title("TRA – Terrorist Risk Assessor")
    st.write("Predicts whether an attack succeeds or fails, using structured historical indicators")

    show_randomizer(incidents, options, saved_models)
    scenario = input_data_sl(options)

    st.divider()
    show_recorded_outcome(scenario)
    show_all_predictions(saved_models, scenario)

with dataset_tab:
    show_dataset(df)
