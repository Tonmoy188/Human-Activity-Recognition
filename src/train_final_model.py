"""Select, train, evaluate and save the final model.

Run from the project folder:  python src/train_final_model.py
Models are chosen by subject-wise cross-validation on the training split only.
The official test split is scored after the choice has been made.
"""
import csv
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from feature_engineering import (add_engineered_features, find_dataset_root,
                                 load_time_domain_indices)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def make_pipe(model, indices):
    """Full pipeline: takes the 561 original columns as input."""
    return Pipeline([
        ("features", FunctionTransformer(
            add_engineered_features, kw_args={"indices": indices})),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def candidates():
    yield "Dummy", "majority", DummyClassifier(strategy="most_frequent")
    for c in (0.01, 0.1, 1.0):
        yield "Logistic Regression", f"C={c}", LogisticRegression(
            C=c, class_weight="balanced", max_iter=5000)
    for c in (1, 10):
        svm = SVC(C=c, class_weight="balanced", random_state=SEED)
        # Calibration gives the app real probabilities
        yield "RBF SVM", f"C={c}", CalibratedClassifierCV(svm, cv=3, ensemble=False)
    for leaf in (1, 3):
        yield "Random Forest", f"min_samples_leaf={leaf}", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=leaf,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def fit_pipe(pipe, X, y, groups):
    """Fit a copy of the pipeline. Calibration folds keep each subject on one side."""
    pipe = clone(pipe)
    if isinstance(pipe.named_steps["model"], CalibratedClassifierCV):
        splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
                      .split(X, y, groups))
        for fit_idx, hold_idx in splits:
            if set(groups[fit_idx]) & set(groups[hold_idx]):
                raise RuntimeError("A subject is on both sides of a calibration fold.")
            if len(np.unique(y[fit_idx])) != len(np.unique(y)):
                raise RuntimeError("A calibration fold is missing a class.")
        pipe.set_params(model__cv=splits)
    return pipe.fit(X, y)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    root = find_dataset_root()
    indices = load_time_domain_indices(root)
    X_train = np.loadtxt(root / "Train" / "X_train.txt")
    y_train = np.loadtxt(root / "Train" / "y_train.txt", dtype=int)
    groups = np.loadtxt(root / "Train" / "subject_id_train.txt", dtype=int)
    X_test = np.loadtxt(root / "Test" / "X_test.txt")
    y_test = np.loadtxt(root / "Test" / "y_test.txt", dtype=int)

    names = {}
    for line in (root / "activity_labels.txt").read_text().splitlines():
        if line.strip():
            number, name = line.split()
            names[int(number)] = name
    labels = sorted(names)

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(X_train, y_train, groups))

    print("Cross-validation on training data (macro F1)")
    cv_rows, best = [], {}
    for family, setting, model in candidates():
        pipe = make_pipe(model, indices)
        scores = []
        for train_idx, val_idx in folds:
            fitted = fit_pipe(pipe, X_train[train_idx], y_train[train_idx], groups[train_idx])
            scores.append(f1_score(y_train[val_idx], fitted.predict(X_train[val_idx]),
                                   labels=labels, average="macro", zero_division=0))
        mean, std = float(np.mean(scores)), float(np.std(scores))
        cv_rows.append([family, setting, round(mean, 4), round(std, 4)])
        print(f"  {family:20s} {setting:20s} {mean:.4f} +/- {std:.4f}", flush=True)
        if family not in best or mean > best[family][0]:
            best[family] = (mean, setting, pipe)

    winner = max(best, key=lambda family: best[family][0])
    print(f"\nSelected by cross-validation: {winner} ({best[winner][1]})")

    print("\nOfficial test set")
    test_rows, fitted_models = [], {}
    for family, (_, setting, pipe) in best.items():
        fitted = fit_pipe(pipe, X_train, y_train, groups)
        predictions = fitted.predict(X_test)
        macro = f1_score(y_test, predictions, labels=labels,
                         average="macro", zero_division=0)
        accuracy = accuracy_score(y_test, predictions)
        fitted_models[family] = (fitted, predictions)
        test_rows.append([family, setting, round(macro, 4), round(accuracy, 4)])
        print(f"  {family:20s} macro F1 {macro:.4f}  accuracy {accuracy:.4f}")

    model, predictions = fitted_models[winner]
    report = classification_report(
        y_test, predictions, labels=labels,
        target_names=[names[i] for i in labels], digits=3, zero_division=0)
    print("\n" + report)

    write_csv(REPORTS_DIR / "cv_results.csv",
              ["model", "setting", "macro_f1_mean", "macro_f1_std"], cv_rows)
    write_csv(REPORTS_DIR / "test_results.csv",
              ["model", "setting", "macro_f1", "accuracy"], test_rows)
    (REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=labels,
        display_labels=[names[i] for i in labels],
        xticks_rotation=90, ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    model_path = MODELS_DIR / "final_model.joblib"
    joblib.dump({"model": model, "model_name": winner, "activity_names": names,
                 "sklearn_version": sklearn.__version__}, model_path, compress=3)

    # A few unseen rows for trying out the app
    np.savetxt(MODELS_DIR / "sample_input.csv", X_test[::300], delimiter=",")

    reloaded = joblib.load(model_path)["model"]
    if not np.allclose(reloaded.predict_proba(X_test), model.predict_proba(X_test)):
        raise RuntimeError("Saved model does not match the trained model.")
    print(f"Saved and verified: {model_path}")


if __name__ == "__main__":
    main()