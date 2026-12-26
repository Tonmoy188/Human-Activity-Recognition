
from pathlib import Path
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[1]

# Load official processed dataset
data = np.load(ROOT / "data" / "processed" / "features.npz")

y = data["y_train"]
groups = data["subjects_train"]

# Load original 561 features separately
matches = list((ROOT / "data").rglob("X_train.txt"))
if len(matches) != 1:
    raise RuntimeError("Could not locate official training data.")

X_original = np.loadtxt(matches[0])
X_engineered = data["X_train"]

if X_original.shape != (len(y), 561):
    raise ValueError("Unexpected original feature dimensions.")

if X_engineered.shape != (len(y), 570):
    raise ValueError("Unexpected engineered feature dimensions.")

cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=42
        )
    ),
    "RBF SVM": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            class_weight="balanced"
        )
    )
}

datasets = {
    "Original 561 features": X_original,
    "Engineered 570 features": X_engineered
}

for dataset_name, X in datasets.items():
    for model_name, model in models.items():

        predictions = np.empty_like(y)

        for train_idx, val_idx in cv.split(X, y, groups):
            if set(groups[train_idx]) & set(groups[val_idx]):
                raise RuntimeError("Subject leakage detected.")

            fitted_model = clone(model)
            fitted_model.fit(X[train_idx], y[train_idx])
            predictions[val_idx] = fitted_model.predict(X[val_idx])

        print("\n", "=" * 55)
        print(dataset_name, "|", model_name)
        print("Macro F1:", round(
            f1_score(y, predictions, average="macro"), 4
        ))
        print("Accuracy:", round(
            accuracy_score(y, predictions), 4
        ))

print("\nFeature comparison completed.")
print("Official test set was not used.")
