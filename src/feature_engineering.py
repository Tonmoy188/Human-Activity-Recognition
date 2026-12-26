"""Feature engineering for the HAPT (activities and postural transitions) dataset.

Run from the project folder:  python src/feature_engineering.py
Import from training code:    from feature_engineering import add_engineered_features
"""
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "processed" / "features.npz"

N_ORIGINAL = 561


def find_dataset_root(data_dir=DATA_DIR):
    """Return the folder that holds features.txt, Train/ and Test/."""
    matches = list(Path(data_dir).rglob("X_train.txt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one X_train.txt under {data_dir}, "
            f"found {len(matches)}. Extract the dataset zip there once."
        )
    return matches[0].parent.parent


def load_time_domain_indices(root):
    """Column positions of the time-domain features (names starting with 't')."""
    lines = (root / "features.txt").read_text(encoding="utf-8").splitlines()
    names = [line.strip() for line in lines if line.strip()]
    if len(names) != N_ORIGINAL:
        raise ValueError(f"Expected {N_ORIGINAL} feature names, found {len(names)}.")
    indices = [i for i, name in enumerate(names) if name.startswith("t")]
    if not indices:
        raise ValueError("No time-domain features found in features.txt.")
    return indices


def add_engineered_features(X, indices):
    """Return the 561 original columns followed by 9 row-wise statistics.

    Each row is processed on its own, so nothing is learned from other rows
    and no information can leak between splits.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != N_ORIGINAL:
        raise ValueError(f"Expected shape (rows, {N_ORIGINAL}), got {X.shape}.")
    if not np.isfinite(X).all():
        raise ValueError("Input contains missing or infinite values.")

    selected = X[:, indices]
    q25, median, q75 = np.percentile(selected, [25, 50, 75], axis=1)

    # Skew and kurtosis are undefined for a constant row; those become 0
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        row_skew = skew(selected, axis=1, bias=False)
        row_kurtosis = kurtosis(selected, axis=1, bias=False)

    stats = np.column_stack([
        selected.mean(axis=1),
        selected.std(axis=1),
        selected.min(axis=1),
        selected.max(axis=1),
        median,
        q25,
        q75,
        np.nan_to_num(row_skew, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(row_kurtosis, nan=0.0, posinf=0.0, neginf=0.0),
    ])
    return np.column_stack([X, stats])


def load_split(root, split, indices):
    """Load one official split ('Train' or 'Test') with labels and subject IDs."""
    folder = root / split
    suffix = split.lower()
    X = np.loadtxt(folder / f"X_{suffix}.txt", ndmin=2)
    y = np.loadtxt(folder / f"y_{suffix}.txt", dtype=int, ndmin=1)
    subjects = np.loadtxt(folder / f"subject_id_{suffix}.txt", dtype=int, ndmin=1)
    if not len(X) == len(y) == len(subjects):
        raise ValueError(f"{split}: features, labels and subjects differ in length.")
    return add_engineered_features(X, indices), y, subjects


def main():
    root = find_dataset_root()
    indices = load_time_domain_indices(root)

    X_train, y_train, subjects_train = load_split(root, "Train", indices)
    X_test, y_test, subjects_test = load_split(root, "Test", indices)

    shared = np.intersect1d(subjects_train, subjects_test)
    if shared.size:
        raise ValueError(f"Subjects in both train and test: {shared.tolist()}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train, y_train=y_train, subjects_train=subjects_train,
        X_test=X_test, y_test=y_test, subjects_test=subjects_test,
        time_indices=np.array(indices),
    )

    print(f"Time-domain features used: {len(indices)}")
    print(f"Train: {X_train.shape}, subjects: {len(np.unique(subjects_train))}, "
          f"classes: {len(np.unique(y_train))}")
    print(f"Test:  {X_test.shape}, subjects: {len(np.unique(subjects_test))}, "
          f"classes: {len(np.unique(y_test))}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()