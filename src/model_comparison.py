
from pathlib import Path
import time
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Locate the project and dataset
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

dataset_dirs = list(DATA_DIR.rglob("X_train.txt"))

if len(dataset_dirs) != 1:
    raise RuntimeError(
        f"Expected one X_train.txt file, found {len(dataset_dirs)}"
    )

TRAIN_DIR = dataset_dirs[0].parent

# Load training data only
X = np.loadtxt(TRAIN_DIR / "X_train.txt")
y = np.loadtxt(TRAIN_DIR / "y_train.txt", dtype=int)
groups = np.loadtxt(TRAIN_DIR / "subject_id_train.txt", dtype=int)

print("Training data:", X.shape)
print("Training labels:", y.shape)
print("Training subjects:", len(np.unique(groups)))

if X.shape[0] != len(y) or len(y) != len(groups):
    raise ValueError("Training data dimensions do not match.")

if len(np.unique(y)) != 12:
    raise ValueError("Expected all 12 activity classes.")

# Three-fold subject-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Real machine-learning models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "RBF Support Vector Machine": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=42
        )
    )
}

results = []

for model_name, model in models.items():
    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    predictions = np.empty_like(y)
    fold_scores = []
    start_time = time.time()

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        # Verify that subjects do not overlap
        train_subjects = set(groups[train_idx])
        val_subjects = set(groups[val_idx])

        if train_subjects.intersection(val_subjects):
            raise RuntimeError("Subject leakage detected!")

        fold_model = clone(model)

        fold_model.fit(X[train_idx], y[train_idx])
        fold_predictions = fold_model.predict(X[val_idx])

        predictions[val_idx] = fold_predictions

        fold_f1 = f1_score(
            y[val_idx],
            fold_predictions,
            average="macro",
            zero_division=0
        )

        fold_scores.append(fold_f1)

        print(
            f"Fold {fold}: "
            f"Macro F1 = {fold_f1:.4f}"
        )

    elapsed = time.time() - start_time

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )

    accuracy = accuracy_score(y, predictions)

    results.append({
        "Model": model_name,
        "Macro F1": macro_f1,
        "Accuracy": accuracy,
        "Weighted F1": weighted_f1,
        "Mean Fold Macro F1": np.mean(fold_scores),
        "Time (seconds)": elapsed
    })

    print(f"\nOut-of-fold Macro F1: {macro_f1:.4f}")
    print(f"Accuracy:             {accuracy:.4f}")
    print(f"Weighted F1:          {weighted_f1:.4f}")
    print(f"Mean fold Macro F1:   {np.mean(fold_scores):.4f}")
    print(f"Time:                 {elapsed:.1f} seconds")

    print("\nPer-class performance:")
    print(classification_report(
        y,
        predictions,
        labels=np.arange(1, 13),
        zero_division=0
    ))

# Final comparison
print("\n" + "=" * 80)
print("FINAL MODEL COMPARISON")
print("=" * 80)

results.sort(key=lambda item: item["Macro F1"], reverse=True)

for result in results:
    print(
        f"{result['Model']:<28} "
        f"Macro F1: {result['Macro F1']:.4f} | "
        f"Accuracy: {result['Accuracy']:.4f} | "
        f"Weighted F1: {result['Weighted F1']:.4f} | "
        f"Time: {result['Time (seconds)']:.1f}s"
    )

print("\nComparison completed.")
print("The official test set was not used.")
