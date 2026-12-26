"""Run with:  streamlit run app.py"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # the saved model imports feature_engineering
from live_predict import RECORDING_HEADER, predict_recording  # noqa: E402
from sensor_test import show_sensor_test  # noqa: E402

MODEL_PATH = ROOT / "models" / "final_model.joblib"
SAMPLE_PATH = ROOT / "models" / "sample_input.csv"
MATRIX_PATH = ROOT / "reports" / "confusion_matrix.png"
FEATURE_NAMES = json.loads((ROOT / "models" / "feature_names.json").read_text())
N_FEATURES = 561


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def check_header(header):
    """A header row must name the 561 features in the order the model expects."""
    if len(header) != N_FEATURES:
        raise ValueError(f"The header has {len(header)} names; expected {N_FEATURES}.")
    for number, (found, expected) in enumerate(zip(header, FEATURE_NAMES), start=1):
        # features.txt repeats 28 names; feature_names.json marks the repeats "_dup1".
        if found not in (expected, expected.split("_dup")[0]):
            raise ValueError(f"Column {number} is '{found}'; expected '{expected}'. "
                             "Columns must be in the order of models/feature_names.json.")


def parse_rows(text):
    """Read rows of 561 numbers, separated by commas or spaces."""
    rows = [line.replace(",", " ").split() for line in text.splitlines()]
    rows = [row for row in rows if row]
    if rows:
        try:
            float(rows[0][0])
        except ValueError:
            check_header([name.strip("\"'") for name in rows[0]])
            rows = rows[1:]
    if not rows:
        raise ValueError("The file has no data rows.")
    for number, row in enumerate(rows, start=1):
        if len(row) != N_FEATURES:
            raise ValueError(
                f"Row {number} has {len(row)} values; expected {N_FEATURES}.")
    try:
        X = np.array(rows, dtype=np.float64)
    except ValueError:
        raise ValueError("The file contains a value that is not a number.")
    if not np.isfinite(X).all():
        raise ValueError("The file contains missing or infinite values.")
    return X


def show_recording(text):
    """A raw phone recording goes to the live model, not the 561-feature model."""
    try:
        results = predict_recording(text)
    except ValueError as error:
        st.error(str(error))
        return
    st.info("This is a phone sensor recording, so the live model is used.")
    st.subheader("Predictions")
    st.dataframe(results, hide_index=True)
    st.download_button("Download predictions",
                       results.to_csv(index=False), "predictions.csv", "text/csv")
    st.subheader("Windows per prediction")
    st.bar_chart(results["Prediction"].value_counts(), horizontal=True)


def main():
    st.set_page_config(page_title="Activity Recognition")
    st.title("Human Activity and Posture Recognition")
    csv_tab, live_tab = st.tabs(["CSV prediction", "Live Sensor Test"])
    with live_tab:
        show_sensor_test()
    with csv_tab:
        csv_prediction()


def csv_prediction():
    if not MODEL_PATH.exists():
        st.error("Model not found. Run: python src/train_final_model.py")
        st.stop()
    bundle = load_bundle()
    model, names = bundle["model"], bundle["activity_names"]
    st.caption(f"Model: {bundle['model_name']}")

    uploaded = st.file_uploader(
        "Upload 561 features per row, or a recording from the Live Sensor Test tab",
        type=["csv", "txt"])
    use_sample = st.checkbox("Use the sample file", disabled=uploaded is not None)

    if uploaded is not None:
        try:
            text = uploaded.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.error("The file is not a text file.")
            st.stop()
    elif use_sample and SAMPLE_PATH.exists():
        text = SAMPLE_PATH.read_text()
    else:
        st.info("Upload a file or tick the sample box.")
        st.stop()

    if text.startswith(RECORDING_HEADER):
        show_recording(text)
        return

    try:
        X = parse_rows(text)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    probabilities = model.predict_proba(X)
    labels = [names[c] for c in model.classes_]
    best = probabilities.argmax(axis=1)

    results = pd.DataFrame({
        "Row": np.arange(1, len(X) + 1),
        "Prediction": [labels[i] for i in best],
        "Confidence (%)": (probabilities.max(axis=1) * 100).round(1),
    })
    st.subheader("Predictions")
    st.dataframe(results, hide_index=True)
    st.download_button("Download predictions",
                       results.to_csv(index=False), "predictions.csv", "text/csv")

    row = st.selectbox("Inspect a row", results["Row"]) - 1
    st.metric("Predicted activity", labels[best[row]],
              f"{probabilities[row, best[row]]:.1%} confidence", delta_color="off")
    st.bar_chart(pd.DataFrame({"Probability": probabilities[row]}, index=labels),
                 horizontal=True)

    st.subheader("Where the model makes mistakes")
    if MATRIX_PATH.exists():
        st.image(str(MATRIX_PATH),
                 caption="Confusion matrix on the official test set. "
                         "Rows are true activities, columns are predictions.")
    else:
        st.warning("reports/confusion_matrix.png is missing.")


main()