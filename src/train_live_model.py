"""Train the model used for live phone input. Does not touch the CSV model.

Model selection uses subject-grouped cross-validation on the training subjects.
The official test subjects are scored once, for the selected model only.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from live_features import RATE, STEP, WINDOW, signals, window_features

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLASSES = range(1, 13)


def load_windows(data):
    """Rebuild the labelled windows from the raw recordings, with subject ids."""
    raw = data / "RawData"
    rows, labels, subjects, recordings = [], [], [], {}
    for experiment, user, activity, first, last in np.loadtxt(raw / "labels.txt", dtype=int):
        if experiment not in recordings:
            name = f"exp{experiment:02d}_user{user:02d}.txt"
            recordings[experiment] = signals(np.loadtxt(raw / f"acc_{name}"),
                                             np.loadtxt(raw / f"gyro_{name}"))
        for start in range(first - 1, last - WINDOW + 1, STEP):   # labels are 1-based
            rows.append(window_features(recordings[experiment], start))
            labels.append(activity)
            subjects.append(user)
    return pd.DataFrame(rows), np.array(labels), np.array(subjects)


def calibrated(estimator, X, y, groups):
    """Fit with probability calibration whose folds keep each subject on one side."""
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X, y, groups))
    for fit, hold in folds:
        assert not set(groups[fit]) & set(groups[hold]), "subject leak in calibration"
        assert len(np.unique(y[fit])) == 12, "class missing in calibration fold"
    return CalibratedClassifierCV(estimator, cv=folds).fit(X, y)


def candidates():
    yield "Dummy", DummyClassifier(strategy="most_frequent")
    for C in (0.1, 1):
        yield f"LogisticRegression C={C}", make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    yield "RandomForest", RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    for C in (1, 10, 100):
        yield f"RBF SVM C={C}", make_pipeline(
            StandardScaler(), SVC(C=C, class_weight="balanced"))


def main():
    data = next((ROOT / "data").rglob("RawData")).parent
    X, y, groups = load_windows(data)
    train_ids = set(np.loadtxt(data / "Train" / "subject_id_train.txt", dtype=int))
    train = np.isin(groups, list(train_ids))
    X_train, y_train, g_train = X[train], y[train], groups[train]
    X_test, y_test = X[~train], y[~train]
    for split, labels in (("Train", y_train), ("Test", y_test)):
        published = np.loadtxt(data / split / f"y_{split.lower()}.txt", dtype=int)
        assert np.array_equal(labels, published), f"{split} windows do not match the dataset"
    assert not train_ids & set(groups[~train]), "subject in both train and test"

    outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(X_train, y_train, g_train))
    results, fitted = [], {}
    for name, estimator in candidates():
        scores = []
        for fit, hold in outer:
            model = calibrated(estimator, X_train.iloc[fit], y_train[fit], g_train[fit])
            predicted = model.predict(X_train.iloc[hold])
            scores.append((f1_score(y_train[hold], predicted, labels=CLASSES, average="macro",
                                    zero_division=0),
                           accuracy_score(y_train[hold], predicted)))
        f1, accuracy = np.array(scores).T
        results.append({"model": name, "cv_macro_f1": f1.mean(), "cv_macro_f1_std": f1.std(),
                        "cv_accuracy": accuracy.mean()})
        fitted[name] = estimator
        print(f"{name:28s} CV macro F1 {f1.mean():.4f} +/- {f1.std():.4f}", flush=True)

    results = pd.DataFrame(results).sort_values("cv_macro_f1", ascending=False)
    best = results.iloc[0]["model"]
    model = calibrated(fitted[best], X_train, y_train, g_train)

    labels_text = json.loads((ROOT / "models" / "activity_labels.json").read_text())
    names = [labels_text[str(i)] for i in CLASSES]
    predicted = model.predict(X_test)
    report = "\n".join([
        f"Selected by CV: {best}",
        f"Test macro F1: {f1_score(y_test, predicted, average='macro'):.4f}",
        f"Test accuracy: {accuracy_score(y_test, predicted):.4f}",
        "",
        classification_report(y_test, predicted, labels=list(CLASSES), target_names=names,
                              digits=3),
        "Confusion matrix (rows true, columns predicted, classes 1 to 12):",
        np.array2string(confusion_matrix(y_test, predicted, labels=list(CLASSES))),
    ])
    print(report)

    results.to_csv(ROOT / "reports" / "live_cv_results.csv", index=False)
    (ROOT / "reports" / "live_test_report.txt").write_text(report + "\n")
    bundle = {"model": model, "model_name": best, "feature_names": list(X.columns),
              "activity_labels": labels_text, "sklearn_version": sklearn.__version__,
              "rate_hz": RATE, "window": WINDOW, "step": STEP}
    path = ROOT / "models" / "live_model.joblib"
    joblib.dump(bundle, path, compress=3)
    again = joblib.load(path)["model"].predict(X_test)
    assert np.array_equal(again, predicted), "reloaded model disagrees"
    print(f"Saved {path.name}, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
