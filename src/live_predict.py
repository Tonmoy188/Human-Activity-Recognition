"""Turn a short buffer of phone readings into one activity prediction."""
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from live_features import RATE, STEP, WINDOW, phone_to_50hz, signals, window_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "live_model.joblib"
MIN_HISTORY = 3 * RATE   # samples needed before the window, so the filters settle
# Mean gravity of the standing training subjects, in g (x, y, z).
STANDING_GRAVITY = np.array([1.006, -0.154, 0.003])


def mounting_rotation(standing):
    """Smallest rotation that turns the wearer's standing gravity into the training one.

    A phone that leans a little on the waist otherwise makes standing look like sitting.
    """
    u = np.asarray(standing, float) / np.linalg.norm(standing)
    v = STANDING_GRAVITY / np.linalg.norm(STANDING_GRAVITY)
    k = np.cross(u, v)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1 + u @ v)


@st.cache_resource
def load_live_model():
    return joblib.load(MODEL_PATH)


def predict(buffer):
    """buffer: {"seq", "acc": [[t_ms, x, y, z]] in m/s^2, "gyro": the same in rad/s}"""
    if not MODEL_PATH.exists():
        return {"seq": buffer["seq"], "error": "models/live_model.joblib is missing."}
    acc, gyro = np.array(buffer["acc"], float), np.array(buffer["gyro"], float)
    acc, gyro = phone_to_50hz(acc[:, 0], acc[:, 1:], gyro[:, 0], gyro[:, 1:])
    if buffer.get("stand"):              # set only after the wearer calibrates
        rotation = mounting_rotation(buffer["stand"])
        acc, gyro = acc @ rotation.T, gyro @ rotation.T
    start = len(acc) - WINDOW            # the most recent 2.56 s
    if start < MIN_HISTORY:
        return {"seq": buffer["seq"], "error": "Not enough readings yet."}

    sig = signals(acc, gyro)
    bundle = load_live_model()
    row = pd.DataFrame([window_features(sig, start)])[bundle["feature_names"]]
    probabilities = bundle["model"].predict_proba(row)[0]
    top = [[bundle["activity_labels"][str(bundle["model"].classes_[i])], float(probabilities[i])]
           for i in np.argsort(probabilities)[::-1][:3]]

    # In training, gravity lay along +X whenever the wearer was upright.
    gravity_x = float(sig["gravity_acc"][start:, 0].mean())
    warning = None
    if gravity_x < -0.7:
        warning = "The phone is upside down. Turn it so the right edge of the screen is up."
    elif gravity_x < 0.7:
        warning = ("Gravity is not along the phone's X axis. That is expected only when lying "
                   "down. Otherwise wear it sideways, right edge of the screen up.")
    return {"seq": buffer["seq"], "top": top, "warning": warning, "gravity_x": gravity_x}


RECORDING_HEADER = "time_utc,t_ms,sensor,x,y,z,unit"


def predict_recording(text):
    """Predict every window of a recording exported by the Live Sensor Test tab."""
    if not MODEL_PATH.exists():
        raise ValueError("models/live_model.joblib is missing.")
    try:
        data = pd.read_csv(io.StringIO(text))
        data[["t_ms", "x", "y", "z"]] = data[["t_ms", "x", "y", "z"]].astype(float)
    except (KeyError, ValueError):
        raise ValueError("The recording is damaged: it has missing columns or non-numbers.")
    if not np.isfinite(data[["t_ms", "x", "y", "z"]].to_numpy()).all():
        raise ValueError("The recording has missing values.")
    acc = data[data["sensor"] == "accelerometer_with_gravity"].sort_values("t_ms")
    gyro = data[data["sensor"] == "gyroscope"].sort_values("t_ms")
    if acc.empty or gyro.empty:
        raise ValueError("The recording needs both accelerometer and gyroscope readings.")

    # Never interpolate across an interruption: split wherever either sensor paused.
    breaks = [-np.inf, np.inf]
    for stream in (acc, gyro):
        t = stream["t_ms"].to_numpy()
        breaks += list(t[1:][np.diff(t) > 500])
    breaks = sorted(set(breaks))

    bundle = load_live_model()
    first, positioned, rows, times = acc["t_ms"].iloc[0], False, [], []
    features = []
    for low, high in zip(breaks[:-1], breaks[1:]):
        a, g = (s[(s["t_ms"] >= low) & (s["t_ms"] < high)] for s in (acc, gyro))
        if len(a) < 2 or len(g) < 2:
            continue
        acc50, gyro50 = phone_to_50hz(a["t_ms"].to_numpy(), a[["x", "y", "z"]].to_numpy(),
                                      g["t_ms"].to_numpy(), g[["x", "y", "z"]].to_numpy())
        if len(acc50) < MIN_HISTORY + WINDOW:
            continue
        sig = signals(acc50, gyro50)
        offset = max(a["t_ms"].iloc[0], g["t_ms"].iloc[0]) - first
        for start in range(MIN_HISTORY, len(acc50) - WINDOW + 1, STEP):
            positioned = positioned or sig["gravity_acc"][start:start + WINDOW, 0].mean() > 0.7
            times.append(round(offset / 1000 + start / RATE, 1))
            rows.append(positioned)
            features.append(window_features(sig, start))
    if not features:
        raise ValueError("The recording is too short. It needs about 6 s without interruption.")

    probabilities = bundle["model"].predict_proba(
        pd.DataFrame(features)[bundle["feature_names"]])
    names = [bundle["activity_labels"][str(c)] for c in bundle["model"].classes_]
    return pd.DataFrame({
        "Start (s)": times,
        "Prediction": [names[p.argmax()] if ok else "Phone not in position"
                       for p, ok in zip(probabilities, rows)],
        "Confidence (%)": [round(float(p.max()) * 100, 1) if ok else None
                           for p, ok in zip(probabilities, rows)],
    })
