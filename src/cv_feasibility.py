"""Assess subject-aware cross-validation feasibility on the official training data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"

NUM_FEATURES = 561
NUM_CLASSES = 12
TRAIN_DIR = Path("Train")
PRIMARY_RANDOM_STATE = 42
FOLD_COUNTS = (2, 3, 4, 5)
DIAGNOSTIC_RANDOM_STATES = (0, 1, 42, 123)


def find_training_root(data_root: Path) -> Path:
    required_files = [
        Path("activity_labels.txt"),
        TRAIN_DIR / "X_train.txt",
        TRAIN_DIR / "y_train.txt",
        TRAIN_DIR / "subject_id_train.txt",
    ]

    candidates = []
    for x_train_file in data_root.rglob("X_train.txt"):
        root = x_train_file.parent.parent
        if all((root / relative).is_file() for relative in required_files):
            candidates.append(root)

    if not candidates:
        raise FileNotFoundError(
            f"No training dataset root found under {data_root} with "
            "activity_labels.txt and Train/X_train.txt, y_train.txt, "
            "and subject_id_train.txt."
        )

    if len(candidates) > 1:
        candidates.sort(key=lambda path: (len(path.parts), str(path)))
        print(f"Note: multiple training roots found; using {candidates[0]}")

    return candidates[0]


def read_text_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_array(path: Path, dtype: type, ndim: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    try:
        array = np.loadtxt(path, dtype=dtype, ndmin=ndim)
    except Exception as exc:
        raise ValueError(f"Could not load {path}: {exc}") from exc

    if array.ndim != ndim:
        raise ValueError(f"Expected {ndim}D data in {path}, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path} contains missing or infinite values.")
    return array


def read_activity_labels(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in read_text_lines(path):
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid activity label line: {line!r}")
        try:
            label = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"Invalid activity label ID: {line!r}") from exc
        name = parts[1].strip()
        if not name:
            raise ValueError(f"Empty activity name for ID {label}.")
        if label in mapping:
            raise ValueError(f"Duplicate activity label ID: {label}")
        mapping[label] = name

    expected = set(range(1, NUM_CLASSES + 1))
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        extra = sorted(set(mapping) - expected)
        raise ValueError(
            f"Activity labels must be IDs 1-{NUM_CLASSES}; "
            f"missing={missing}, extra={extra}."
        )
    return mapping


def validate_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    subject_train: np.ndarray,
) -> set[int]:
    if x_train.ndim != 2 or x_train.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected X_train with {NUM_FEATURES} columns, got shape {x_train.shape}."
        )
    if x_train.shape[0] != y_train.shape[0] or x_train.shape[0] != subject_train.shape[0]:
        raise ValueError("X_train, y_train, and subject_id_train row counts do not match.")
    if np.any(subject_train <= 0):
        raise ValueError("Subject IDs must be positive integers.")

    expected_labels = set(range(1, NUM_CLASSES + 1))
    actual_labels = set(np.unique(y_train).tolist())
    if actual_labels != expected_labels:
        missing = sorted(expected_labels - actual_labels)
        extra = sorted(actual_labels - expected_labels)
        raise ValueError(
            f"Training labels must be 1-{NUM_CLASSES}; missing={missing}, extra={extra}."
        )

    return set(np.unique(subject_train).tolist())


def counts_for(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels, minlength=NUM_CLASSES + 1)[1:]


def print_class_subject_distribution(
    y_train: np.ndarray,
    subject_train: np.ndarray,
    activity_labels: dict[int, str],
) -> None:
    print("\nClass distribution by subject (official training data only)")
    total_samples = int(len(y_train))
    class_totals = np.array([int(np.sum(y_train == label)) for label in range(1, NUM_CLASSES + 1)])
    print(f"Total samples: {total_samples}; sum of class totals: {int(class_totals.sum())}")

    for label in range(1, NUM_CLASSES + 1):
        mask = y_train == label
        total = int(mask.sum())
        subject_ids, subject_counts = np.unique(subject_train[mask], return_counts=True)
        pairs = ", ".join(
            f"{subject}:{count}" for subject, count in zip(subject_ids, subject_counts)
        )
        marker = "  [rare transition]" if label >= 7 else ""
        print(
            f"Class {label:2d} {activity_labels[label]:<22s} "
            f"total={total:4d} subjects={len(subject_ids):2d}{marker}"
        )
        print(f"  {pairs}")


def print_rare_class_summary(
    y_train: np.ndarray,
    subject_train: np.ndarray,
    activity_labels: dict[int, str],
) -> None:
    print("\nRare posture-transition classes (7-12)")
    for label in range(7, NUM_CLASSES + 1):
        mask = y_train == label
        subject_ids, subject_counts = np.unique(subject_train[mask], return_counts=True)
        pairs = ", ".join(
            f"{subject}:{count}" for subject, count in zip(subject_ids, subject_counts)
        )
        print(
            f"  {label:2d} {activity_labels[label]:<22s} "
            f"total={int(mask.sum()):3d} subjects={len(subject_ids):2d} | {pairs}"
        )


def evaluate_folds(
    n_splits: int,
    random_state: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    activity_labels: dict[int, str],
    verbose: bool,
) -> dict[str, object]:
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    folds = list(splitter.split(x_train, y_train, groups))

    if len(folds) != n_splits:
        raise RuntimeError(
            f"Expected {n_splits} folds, got {len(folds)} for random_state={random_state}."
        )

    min_validation = np.full(NUM_CLASSES, np.iinfo(np.int64).max, dtype=np.int64)
    min_training = np.full(NUM_CLASSES, np.iinfo(np.int64).max, dtype=np.int64)
    validation_missing_folds = np.zeros(NUM_CLASSES, dtype=np.int64)
    training_missing_folds = np.zeros(NUM_CLASSES, dtype=np.int64)
    folds_with_validation_gap = 0
    folds_with_training_gap = 0
    all_training_complete = True
    all_validation_complete = True
    group_leakage = False

    if verbose:
        print(f"\n=== {n_splits}-fold StratifiedGroupKFold | random_state={random_state} ===")

    for fold_number, (train_index, validation_index) in enumerate(folds, start=1):
        train_groups = set(groups[train_index].tolist())
        validation_groups = set(groups[validation_index].tolist())
        shared_subjects = train_groups & validation_groups
        if shared_subjects:
            group_leakage = True
            raise RuntimeError(
                f"Subject leakage in fold {fold_number}: {sorted(shared_subjects)}"
            )

        train_counts = counts_for(y_train[train_index])
        validation_counts = counts_for(y_train[validation_index])
        missing_validation = [
            label
            for label, count in enumerate(validation_counts, start=1)
            if count == 0
        ]
        missing_training = [
            label
            for label, count in enumerate(train_counts, start=1)
            if count == 0
        ]

        if missing_validation:
            folds_with_validation_gap += 1
            all_validation_complete = False
        if missing_training:
            folds_with_training_gap += 1
            all_training_complete = False

        min_validation = np.minimum(min_validation, validation_counts)
        min_training = np.minimum(min_training, train_counts)
        validation_missing_folds += (validation_counts == 0)
        training_missing_folds += (train_counts == 0)

        if verbose:
            print(
                f"Fold {fold_number}/{n_splits}: "
                f"train={len(train_index)}, validation={len(validation_index)}"
            )
            print(
                "  train counts 1-12: "
                + " ".join(
                    f"{label}:{count}"
                    for label, count in enumerate(train_counts, start=1)
                )
            )
            print(
                "  validation counts 1-12: "
                + " ".join(
                    f"{label}:{count}"
                    for label, count in enumerate(validation_counts, start=1)
                )
            )
            print(
                "  missing in validation: "
                + (str(missing_validation) if missing_validation else "none")
            )
            print(
                "  missing in training: "
                + (str(missing_training) if missing_training else "none")
            )
            print("  subject separation: OK (no shared subject)")

    summary = {
        "n_splits": n_splits,
        "random_state": random_state,
        "min_validation": min_validation,
        "min_training": min_training,
        "validation_missing_folds": validation_missing_folds,
        "training_missing_folds": training_missing_folds,
        "folds_with_validation_gap": folds_with_validation_gap,
        "folds_with_training_gap": folds_with_training_gap,
        "all_training_complete": all_training_complete,
        "all_validation_complete": all_validation_complete,
        "group_leakage": group_leakage,
    }

    if verbose:
        print(
            f"  folds with any missing validation class: "
            f"{folds_with_validation_gap}/{n_splits}"
        )
        print(
            f"  folds with any missing training class: "
            f"{folds_with_training_gap}/{n_splits}"
        )
        print("  minimum counts per class across folds:")
        for label in range(1, NUM_CLASSES + 1):
            print(
                f"    {label:2d} {activity_labels[label]:<22s} "
                f"min_validation={int(min_validation[label - 1]):4d} "
                f"min_training={int(min_training[label - 1]):4d} "
                f"folds_missing_validation={int(validation_missing_folds[label - 1])}"
            )
        print(
            "  all 12 classes present in every training fold: "
            + ("yes" if all_training_complete else "NO")
        )
        print(
            "  all 12 classes present in every validation fold: "
            + ("yes" if all_validation_complete else "NO")
        )
        print(f"  subject leakage: {'none' if not group_leakage else 'DETECTED'}")

    return summary


def print_random_state_diagnostics(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    activity_labels: dict[int, str],
) -> None:
    print("\n=== Random-state diagnostics (not used for fold-count selection) ===")
    print(
        "n_splits  random_state  folds_with_val_gap  folds_with_train_gap  "
        "min_validation_overall  all_training_complete"
    )
    for n_splits in FOLD_COUNTS:
        for random_state in DIAGNOSTIC_RANDOM_STATES:
            summary = evaluate_folds(
                n_splits,
                random_state,
                x_train,
                y_train,
                groups,
                activity_labels,
                verbose=False,
            )
            print(
                f"{summary['n_splits']:>9}  {summary['random_state']:>13}  "
                f"{summary['folds_with_validation_gap']:>20}  "
                f"{summary['folds_with_training_gap']:>22}  "
                f"{int(summary['min_validation'].min()):>24}  "
                f"{str(summary['all_training_complete']):>24}"
            )


def recommend_fold_count(
    summaries: dict[int, dict[str, object]],
    activity_labels: dict[int, str],
) -> None:
    fully_covered = [
        n_splits
        for n_splits, summary in summaries.items()
        if summary["all_training_complete"]
        and summary["all_validation_complete"]
        and not summary["group_leakage"]
    ]

    print("\nRecommendation")
    if 3 in fully_covered:
        print("Use 3 folds. It is the best balance for this dataset:")
        print("  - all 12 classes appear in every training and validation fold;")
        print("  - each model is trained on about two-thirds of the data;")
        print("  - the rarest validation-fold counts remain larger than in 4-5 folds.")
        print("Rare-class minimum validation counts by fold count:")
        for n_splits in FOLD_COUNTS:
            summary = summaries[n_splits]
            parts = ", ".join(
                f"{activity_labels[label]}={int(summary['min_validation'][label - 1])}"
                for label in range(7, NUM_CLASSES + 1)
            )
            print(f"  {n_splits} folds: {parts}")
        print(
            "2 folds has the largest rare-class validation counts but only two folds "
            "and 50% training data. 4-5 folds use more training data but thinner "
            "rare-class validation; report per-fold results and aggregate out-of-fold "
            "predictions."
        )
        print(
            "Even with 3 folds, rare-class estimates remain limited; report uncertainty "
            "and avoid treating per-fold rare-class metrics as precise."
        )
    elif fully_covered:
        recommended = max(fully_covered)
        print(
            f"Use {recommended} folds: it is the largest 2-5 fold setup with all 12 "
            "classes present in every training and validation fold and no subject leakage."
        )
        print(
            "This preserves complete class coverage while using more training data per fold "
            "than a smaller split."
        )
    else:
        print(
            "No 2-5 fold setup has complete 12-class coverage in every training and "
            "validation fold. Do not treat any of these splits as fully reliable."
        )
        print(
            "Use 2 folds only as a coarse diagnostic with explicit missing-class reporting, "
            "or use a repeated subject-aware CV protocol that reports missing classes. "
            "Collecting more rare-class examples is the substantive fix."
        )


def main() -> int:
    try:
        training_root = find_training_root(DATA_ROOT)
        print(f"Training dataset root: {training_root}")

        x_train = load_array(training_root / TRAIN_DIR / "X_train.txt", np.float64, 2)
        y_train = load_array(training_root / TRAIN_DIR / "y_train.txt", np.int64, 1)
        subject_train = load_array(
            training_root / TRAIN_DIR / "subject_id_train.txt", np.int64, 1
        )

        activity_labels = read_activity_labels(
            training_root / "activity_labels.txt"
        )
        subjects = validate_training_data(x_train, y_train, subject_train)

        print(f"X_train shape: {x_train.shape}")
        print(f"Training samples: {len(y_train)}")
        print(f"Training subjects: {len(subjects)}")
        print(f"Feature columns: {x_train.shape[1]}")
        print(f"Classes: {NUM_CLASSES}")

        print_class_subject_distribution(y_train, subject_train, activity_labels)
        print_rare_class_summary(y_train, subject_train, activity_labels)

        summaries = {}
        print("\nPRIMARY EVALUATION | random_state=42")
        for n_splits in FOLD_COUNTS:
            summaries[n_splits] = evaluate_folds(
                n_splits,
                PRIMARY_RANDOM_STATE,
                x_train,
                y_train,
                subject_train,
                activity_labels,
                verbose=True,
            )

        print_random_state_diagnostics(
            x_train, y_train, subject_train, activity_labels
        )
        recommend_fold_count(summaries, activity_labels)
        print("\nCV feasibility analysis completed successfully.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())