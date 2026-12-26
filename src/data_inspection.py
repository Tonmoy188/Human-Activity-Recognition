"""Validate the HAPT dataset and save the project's feature and label metadata."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

NUM_FEATURES = 561
NUM_CLASSES = 12
EXPECTED_SUBJECT_COUNT = 30

TRAIN_DIR = Path("Train")
TEST_DIR = Path("Test")


def find_dataset_root(data_root: Path) -> Path:
    required_files = [
        Path("activity_labels.txt"),
        TRAIN_DIR / "X_train.txt",
        TRAIN_DIR / "y_train.txt",
        TRAIN_DIR / "subject_id_train.txt",
        TEST_DIR / "X_test.txt",
        TEST_DIR / "y_test.txt",
        TEST_DIR / "subject_id_test.txt",
    ]

    candidates = []
    for features_file in data_root.rglob("features.txt"):
        root = features_file.parent
        if all((root / relative).is_file() for relative in required_files):
            candidates.append(root)

    if not candidates:
        raise FileNotFoundError(
            f"No dataset root found under {data_root} with features.txt, "
            "activity_labels.txt, and the Train/Test data files."
        )

    if len(candidates) > 1:
        candidates.sort(key=lambda path: (len(path.parts), str(path)))
        print(f"Note: multiple dataset roots found; using {candidates[0]}")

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


def read_feature_names(path: Path) -> list[str]:
    names = read_text_lines(path)
    if not names:
        raise ValueError(f"Feature name file is empty: {path}")
    return names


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


def make_unique_feature_names(names: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    seen: set[str] = set()
    counts: dict[str, int] = {}
    unique_names: list[str] = []
    duplicates: list[tuple[str, str]] = []

    for name in names:
        if name not in seen:
            seen.add(name)
            counts[name] = 1
            unique_names.append(name)
            continue

        suffix = counts[name]
        while True:
            candidate = f"{name}_dup{suffix}"
            suffix += 1
            if candidate not in seen:
                break
        counts[name] = suffix
        seen.add(candidate)
        unique_names.append(candidate)
        duplicates.append((name, candidate))

    return unique_names, duplicates


def validate_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    subject_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    subject_test: np.ndarray,
    feature_names: list[str],
    activity_labels: dict[int, str],
) -> tuple[set[int], set[int]]:
    if x_train.shape[1] != NUM_FEATURES or x_test.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} feature columns, got "
            f"{x_train.shape[1]} train and {x_test.shape[1]} test."
        )
    if x_train.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature file has {len(feature_names)} names but X has "
            f"{x_train.shape[1]} columns."
        )
    if x_train.shape[0] != y_train.shape[0] or x_train.shape[0] != subject_train.shape[0]:
        raise ValueError("X_train, y_train, and subject_id_train row counts do not match.")
    if x_test.shape[0] != y_test.shape[0] or x_test.shape[0] != subject_test.shape[0]:
        raise ValueError("X_test, y_test, and subject_id_test row counts do not match.")

    expected_labels = set(range(1, NUM_CLASSES + 1))
    for split_name, labels in (("train", y_train), ("test", y_test)):
        actual_labels = set(np.unique(labels).tolist())
        if actual_labels != expected_labels:
            missing = sorted(expected_labels - actual_labels)
            extra = sorted(actual_labels - expected_labels)
            raise ValueError(
                f"{split_name} labels must be 1-{NUM_CLASSES}; "
                f"missing={missing}, extra={extra}."
            )

    if np.any(subject_train <= 0) or np.any(subject_test <= 0):
        raise ValueError("Subject IDs must be positive integers.")

    train_subjects = set(np.unique(subject_train).tolist())
    test_subjects = set(np.unique(subject_test).tolist())
    overlap = train_subjects & test_subjects
    if overlap:
        raise ValueError(f"Train/test subject overlap detected: {sorted(overlap)}")
    if len(train_subjects | test_subjects) != EXPECTED_SUBJECT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SUBJECT_COUNT} unique subjects across splits, "
            f"found {len(train_subjects | test_subjects)}."
        )

    return train_subjects, test_subjects


def report_feature_ranges(x_train: np.ndarray, x_test: np.ndarray) -> None:
    global_min = float(min(x_train.min(), x_test.min()))
    global_max = float(max(x_train.max(), x_test.max()))
    per_feature_min = np.minimum(x_train.min(axis=0), x_test.min(axis=0))
    per_feature_max = np.maximum(x_train.max(axis=0), x_test.max(axis=0))
    constant_features = int(np.sum(per_feature_min == per_feature_max))

    print(f"Global feature range: [{global_min:.6f}, {global_max:.6f}]")
    print(f"Per-feature lower bound range: [{per_feature_min.min():.6f}, {per_feature_min.max():.6f}]")
    print(f"Per-feature upper bound range: [{per_feature_max.min():.6f}, {per_feature_max.max():.6f}]")
    print(f"Constant features (min == max): {constant_features}")


def print_class_distribution(y: np.ndarray, activity_labels: dict[int, str], split_name: str) -> None:
    counts = np.bincount(y, minlength=NUM_CLASSES + 1)[1:]
    print(f"{split_name} class distribution ({len(y)} rows):")
    for label in range(1, NUM_CLASSES + 1):
        count = int(counts[label - 1])
        print(f"  {label:2d} {activity_labels[label]:<22s} {count:5d} ({count / len(y):6.2%})")


def main() -> int:
    try:
        dataset_root = find_dataset_root(DATA_ROOT)
        print(f"Dataset root: {dataset_root}")

        x_train = load_array(dataset_root / TRAIN_DIR / "X_train.txt", np.float64, 2)
        y_train = load_array(dataset_root / TRAIN_DIR / "y_train.txt", np.int64, 1)
        subject_train = load_array(
            dataset_root / TRAIN_DIR / "subject_id_train.txt", np.int64, 1
        )
        x_test = load_array(dataset_root / TEST_DIR / "X_test.txt", np.float64, 2)
        y_test = load_array(dataset_root / TEST_DIR / "y_test.txt", np.int64, 1)
        subject_test = load_array(
            dataset_root / TEST_DIR / "subject_id_test.txt", np.int64, 1
        )

        feature_names = read_feature_names(dataset_root / "features.txt")
        activity_labels = read_activity_labels(dataset_root / "activity_labels.txt")

        print(f"Train X shape: {x_train.shape}")
        print(f"Test X shape: {x_test.shape}")
        print(f"Train y/subject rows: {len(y_train)}/{len(subject_train)}")
        print(f"Test y/subject rows: {len(y_test)}/{len(subject_test)}")
        print(f"Feature name lines: {len(feature_names)}")
        print(f"Original unique feature names: {len(set(feature_names))}")

        original_counts = Counter(feature_names)
        duplicate_names = {name: count for name, count in original_counts.items() if count > 1}
        print(f"Duplicate feature names: {len(duplicate_names)}")
        for name, count in list(duplicate_names.items())[:10]:
            print(f"  {name}: {count} occurrences")

        unique_feature_names, renamed = make_unique_feature_names(feature_names)
        print(f"Unique feature names after disambiguation: {len(unique_feature_names)}")
        print(f"Renamed duplicate entries: {len(renamed)}")
        for original, renamed_name in renamed[:10]:
            print(f"  {original} -> {renamed_name}")

        train_subjects, test_subjects = validate_data(
            x_train,
            y_train,
            subject_train,
            x_test,
            y_test,
            subject_test,
            feature_names,
            activity_labels,
        )

        print(f"Train subjects: {len(train_subjects)}")
        print(f"Test subjects: {len(test_subjects)}")
        print(f"Train/test subject overlap: none")
        print(f"Total unique subjects: {len(train_subjects | test_subjects)}")
        print(f"Train subject IDs: {sorted(train_subjects)}")
        print(f"Test subject IDs: {sorted(test_subjects)}")

        report_feature_ranges(x_train, x_test)
        print_class_distribution(y_train, activity_labels, "Train")
        print_class_distribution(y_test, activity_labels, "Test")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        feature_names_path = MODELS_DIR / "feature_names.json"
        activity_labels_path = MODELS_DIR / "activity_labels.json"

        feature_names_path.write_text(
            json.dumps(unique_feature_names, indent=2) + "\n",
            encoding="utf-8",
        )
        activity_labels_path.write_text(
            json.dumps(
                {str(label): activity_labels[label] for label in sorted(activity_labels)},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        saved_feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))
        saved_activity_labels = json.loads(
            activity_labels_path.read_text(encoding="utf-8")
        )
        expected_activity_labels = {
            str(label): activity_labels[label] for label in sorted(activity_labels)
        }

        if saved_feature_names != unique_feature_names:
            raise RuntimeError("Saved feature names do not match the validated ordered names.")
        if saved_activity_labels != expected_activity_labels:
            raise RuntimeError("Saved activity labels do not match the validated mapping.")

        print(f"Saved ordered feature names: {feature_names_path}")
        print(f"Saved activity label mapping: {activity_labels_path}")
        print("Dataset inspection completed successfully.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())