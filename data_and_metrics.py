"""Data loading, preprocessing, mini-batching, and metrics for Sign MNIST."""

import csv
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pandas as pd

IMG_SHAPE = (28, 28)
NUM_FEATURES = 784
NUM_CLASSES = 24
CLASS_NAMES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y'
]
# Labels 9 (J) and 25 (Z) are missing because those signs need motion.
ORIGINAL_LABEL_VALUES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
]
EPSILON = 1e-8

def _read_single_csv(csv_path, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Read one CSV, check its schema, and remove invalid rows."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with open(path, "r", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), [])
    if len(header) != len(set(header)):
        raise ValueError(f"{path.name} contains duplicate column names.")
    frame = pd.read_csv(path)
    if frame.shape[1] != NUM_FEATURES + 1:
        raise ValueError(f"{path.name} must have {NUM_FEATURES + 1} columns.")
    if str(frame.columns[0]).strip().lower() != "label":
        raise ValueError("The first CSV column must be named 'label'.")
    if len(frame) == 0:
        raise ValueError(f"{path.name} contains no rows.")

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    labels = numeric.iloc[:, 0].to_numpy(dtype=np.float64)
    pixels = numeric.iloc[:, 1:].to_numpy(dtype=np.float64)

    valid = np.isfinite(labels) & np.isfinite(pixels).all(axis=1)
    valid &= labels == np.floor(labels)
    valid &= np.isin(labels, ORIGINAL_LABEL_VALUES)
    valid &= ((pixels >= 0) & (pixels <= 255)).all(axis=1)
    valid &= (pixels == np.floor(pixels)).all(axis=1)

    removed = int(len(frame) - valid.sum())
    if verbose and removed:
        print(f"{path.name}: removed {removed} invalid rows.")
    if not valid.any():
        raise ValueError(f"{path.name} has no valid rows after cleaning.")
    return pixels[valid].astype(np.float32), labels[valid].astype(np.int64)

def _remove_training_duplicates(X, y, verbose: bool = False):
    """Remove conflicting duplicates and keep one copy of exact duplicates."""
    labels_for_pixels = {}
    conflicts = set()
    for index in range(len(X)):
        key = X[index].tobytes()
        label = int(y[index])
        if key not in labels_for_pixels:
            labels_for_pixels[key] = label
        elif labels_for_pixels[key] != label:
            conflicts.add(key)

    kept = []
    seen = set()
    exact_removed = 0
    conflict_removed = 0
    for index in range(len(X)):
        key = X[index].tobytes()
        if key in conflicts:
            conflict_removed += 1
        elif key in seen:
            exact_removed += 1
        else:
            seen.add(key)
            kept.append(index)

    if verbose:
        print(f"Duplicates removed: {exact_removed} exact, {conflict_removed} conflicting.")
    kept = np.array(kept, dtype=np.int64)
    return X[kept], y[kept]

def _remap_labels(y_original) -> np.ndarray:
    """Map original labels 0..8 and 10..24 to indices 0..23."""
    label_to_index = {old: new for new, old in enumerate(ORIGINAL_LABEL_VALUES)}
    remapped = []
    for label in y_original:
        label = int(label)
        if label not in label_to_index:
            raise ValueError(f"Invalid original label: {label}")
        remapped.append(label_to_index[label])
    return np.array(remapped, dtype=np.int64)

def load_and_clean_csv(train_csv_path, test_csv_path=None, verbose: bool = False):
    """Load and clean the CSVs and return raw float32 pixels and labels."""
    X_train, y_train_original = _read_single_csv(train_csv_path, verbose)
    X_train, y_train_original = _remove_training_duplicates(
        X_train, y_train_original, verbose
    )
    if test_csv_path is None:
        return X_train, _remap_labels(y_train_original)

    X_test, y_test_original = _read_single_csv(test_csv_path, verbose)

    # Remove train/test overlaps from TRAIN only; keep the test set untouched.
    test_keys = {row.tobytes() for row in X_test}
    keep_train = [
        i for i in range(len(X_train)) if X_train[i].tobytes() not in test_keys
    ]
    if len(keep_train) != len(X_train):
        if verbose:
            print(f"Removed {len(X_train) - len(keep_train)} overlapping train rows.")
        keep_train = np.array(keep_train, dtype=np.int64)
        X_train = X_train[keep_train]
        y_train_original = y_train_original[keep_train]
    if len(X_train) == 0:
        raise ValueError("No training rows remain after overlap removal.")

    y_train = _remap_labels(y_train_original)
    y_test = _remap_labels(y_test_original)
    unseen = np.setdiff1d(np.unique(y_test), np.unique(y_train))
    if unseen.size:
        raise ValueError(
            f"Test set contains classes absent from training: {unseen.tolist()}"
        )
    return X_train, y_train, X_test, y_test

def stratified_train_val_split(X, y, val_ratio: float = 0.15, seed: int = 42):
    """Split data into train and validation sets keeping class ratios."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and X/y must have equal lengths.")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    for class_label in np.unique(y):
        class_indices = np.where(y == class_label)[0]
        shuffled = rng.permutation(class_indices)
        count = len(shuffled)
        val_count = int(round(count * val_ratio))
        if val_count == 0 and count > 1:
            val_count = 1
        if val_count >= count:
            val_count = count - 1
        val_indices.extend(shuffled[:val_count])
        train_indices.extend(shuffled[val_count:])

    train_indices = np.array(train_indices, dtype=np.int64)
    val_indices = np.array(val_indices, dtype=np.int64)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return (
        X[train_indices].astype(np.float32), y[train_indices].astype(np.int64),
        X[val_indices].astype(np.float32), y[val_indices].astype(np.int64),
    )

def fit_stats(X_train, norm_mode: str = "standard") -> dict:
    """Fit standardization or min-max statistics on training data only."""
    X_train = np.asarray(X_train, dtype=np.float32)
    if X_train.ndim != 2 or 0 in X_train.shape:
        raise ValueError("X_train must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train must not contain NaN or Inf.")
    if norm_mode not in ("standard", "minmax"):
        raise ValueError("norm_mode must be 'standard' or 'minmax'.")

    if norm_mode == "standard":
        mean = np.mean(X_train, axis=0).astype(np.float32)
        std = np.maximum(np.std(X_train, axis=0), np.float32(EPSILON))
        return {"norm_mode": "standard", "mean": mean, "std": std.astype(np.float32)}

    low = np.min(X_train, axis=0).astype(np.float32)
    high = np.max(X_train, axis=0).astype(np.float32)
    return {"norm_mode": "minmax", "min": low, "max": high}

def preprocess_batch(X, stats: dict, scale_255: bool = False) -> np.ndarray:
    """Normalize a non-empty 2D batch using statistics from fit_stats()."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain NaN or Inf.")
    if not isinstance(stats, dict) or "norm_mode" not in stats:
        raise ValueError("stats must come from fit_stats().")
    if scale_255:
        X = X / np.float32(255.0)

    mode = stats["norm_mode"]
    if mode == "standard":
        if "mean" not in stats or "std" not in stats:
            raise ValueError("Standard statistics require 'mean' and 'std'.")
        low = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        if low.shape != std.shape:
            raise ValueError("Normalization statistics have mismatched shapes.")
        if not np.all(np.isfinite(std)) or np.any(std <= 0):
            raise ValueError("Standard deviation statistics must be finite and positive.")
        scale = std
    elif mode == "minmax":
        if "min" not in stats or "max" not in stats:
            raise ValueError("Min-max statistics require 'min' and 'max'.")
        low = np.asarray(stats["min"], dtype=np.float32)
        high = np.asarray(stats["max"], dtype=np.float32)
        if low.shape != high.shape:
            raise ValueError("Normalization statistics have mismatched shapes.")
        span = high - low
        if not np.all(np.isfinite(span)):
            raise ValueError("Normalization statistics must be finite.")
        if np.any(span < 0):
            raise ValueError("Min-max statistics must have max >= min.")
        scale = np.maximum(span, np.float32(EPSILON))
    else:
        raise ValueError("Unknown normalization mode in stats.")

    if low.ndim != 1 or low.shape[0] != X.shape[1]:
        raise ValueError("Feature count does not match stats.")
    if not np.all(np.isfinite(low)):
        raise ValueError("Normalization statistics must be finite.")
    return ((X - low) / scale).astype(np.float32)

def preprocess_single(x, stats: dict, scale_255: bool = False) -> np.ndarray:
    """Normalize a flat array, 28x28 grayscale, RGB/RGBA image, or path."""
    if isinstance(x, (str, Path)):
        path = Path(x)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        from PIL import Image
        with Image.open(path) as image:
            gray = image.convert("L")
            if gray.size != (IMG_SHAPE[1], IMG_SHAPE[0]):
                gray = gray.resize((IMG_SHAPE[1], IMG_SHAPE[0]))
            flat = np.asarray(gray, dtype=np.float32).reshape(-1)
    else:
        array = np.asarray(x, dtype=np.float32)
        if not np.all(np.isfinite(array)):
            raise ValueError("Image must not contain NaN or Inf.")
        if array.size and (array.min() < 0 or array.max() > 255):
            raise ValueError("Image pixels must be between 0 and 255.")
        if array.ndim == 1 and array.shape[0] == NUM_FEATURES:
            flat = array
        elif array.ndim == 2 and array.shape == IMG_SHAPE:
            flat = array.reshape(-1)
        elif array.ndim == 3 and array.shape[:2] == IMG_SHAPE and array.shape[2] in (3, 4):
            from PIL import Image
            gray = Image.fromarray(array.astype(np.uint8)).convert("L")
            flat = np.asarray(gray, dtype=np.float32).reshape(-1)
        else:
            raise ValueError(
                f"Expected (784,), (28, 28), or (28, 28, 3/4); got {array.shape}."
            )

    return preprocess_batch(
        flat.reshape(1, -1), stats, scale_255=scale_255
    )[0].astype(np.float32)

def create_mini_batches(
    X, y, batch_size: int = 64, shuffle: bool = True, seed=None, drop_last: bool = False
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield aligned mini-batches, optionally dropping the final partial batch."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples.")
    if len(X) == 0:
        raise ValueError("X and y must be non-empty.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError("batch_size must be a positive integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    indices = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(X), batch_size):
        batch_indices = indices[start:start + batch_size]
        if drop_last and len(batch_indices) < batch_size:
            break
        yield X[batch_indices], y[batch_indices]

def _resolve_class_names(class_names, num_classes: int) -> list:
    """Use provided class names or default names for num_classes."""
    if num_classes <= 0:
        raise ValueError("num_classes must be a positive integer.")
    if class_names is None:
        if num_classes > len(CLASS_NAMES):
            raise ValueError(
                f"num_classes cannot exceed the {len(CLASS_NAMES)} supported classes."
            )
        return list(CLASS_NAMES[:num_classes])
    if len(class_names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names.")
    return list(class_names)

def _to_class_indices(predictions, num_classes=None):
    """Convert class indices or a probability matrix to 1D int64 indices."""
    array = np.asarray(predictions)
    if array.ndim == 2:
        if array.shape[1] == 0:
            raise ValueError("Prediction matrix has no columns.")
        if num_classes is not None and array.shape[1] != num_classes:
            raise ValueError(f"Prediction matrix needs {num_classes} columns.")
        if not np.all(np.isfinite(array.astype(np.float64))):
            raise ValueError("Predictions contain NaN or Inf.")
        return np.argmax(array, axis=1).astype(np.int64)

    if array.ndim != 1:
        raise ValueError(f"Unsupported prediction shape {array.shape}.")
    numeric = array.astype(np.float64)
    if numeric.size and not np.all(np.isfinite(numeric)):
        raise ValueError("Predictions contain NaN or Inf.")
    if numeric.size and not np.all(numeric == np.floor(numeric)):
        raise ValueError("1D predictions must be integer indices.")
    indices = numeric.astype(np.int64)
    if indices.size and np.any(indices < 0):
        raise ValueError("Class indices must be non-negative.")
    limit = num_classes if num_classes is not None else len(CLASS_NAMES)
    if indices.size and np.any(indices >= limit):
        raise ValueError(f"Class indices must be in 0..{limit - 1}.")
    return indices

def one_hot_encode(y, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Convert integer labels into a float32 one-hot matrix."""
    array = np.asarray(y)
    if array.ndim != 1:
        raise ValueError("y must be 1D.")
    indices = _to_class_indices(array, num_classes)
    one_hot = np.zeros((len(indices), num_classes), dtype=np.float32)
    one_hot[np.arange(len(indices)), indices] = 1.0
    return one_hot

def compute_accuracy(y_true, y_pred, num_classes: int = NUM_CLASSES) -> float:
    """Return the fraction of correct predictions."""
    true_idx = _to_class_indices(y_true, num_classes)
    pred_idx = _to_class_indices(y_pred, num_classes)
    if len(true_idx) != len(pred_idx) or len(true_idx) == 0:
        raise ValueError("Need matching, non-empty labels.")
    return float(np.mean(true_idx == pred_idx))

def compute_confusion_matrix(
    y_true, y_pred, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Return a matrix with rows=true class and columns=predicted class."""
    true_idx = _to_class_indices(y_true, num_classes)
    pred_idx = _to_class_indices(y_pred, num_classes)
    if len(true_idx) != len(pred_idx):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(true_idx) == 0:
        raise ValueError("Need matching, non-empty labels.")
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted_label in zip(true_idx, pred_idx):
        confusion[true_label, predicted_label] += 1
    return confusion

def _report_from_confusion(confusion, names):
    """Build the classification report from one confusion matrix."""
    per_class = []
    total_support = 0
    for class_index, name in enumerate(names):
        tp = int(confusion[class_index, class_index])
        support = int(confusion[class_index, :].sum())
        predicted = int(confusion[:, class_index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "class_index": class_index, "class_name": name,
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "support": support,
        })
        total_support += support

    weighted_f1 = sum(item["f1"] * item["support"] for item in per_class) / total_support if total_support else 0.0
    weighted_precision = sum(item["precision"] * item["support"] for item in per_class) / total_support if total_support else 0.0
    weighted_recall = sum(item["recall"] * item["support"] for item in per_class) / total_support if total_support else 0.0
    return {
        "per_class": per_class,
        "macro_precision": float(np.mean([item["precision"] for item in per_class])),
        "macro_recall": float(np.mean([item["recall"] for item in per_class])),
        "macro_f1": float(np.mean([item["f1"] for item in per_class])),
        "weighted_f1": float(weighted_f1),
        "weighted_precision": float(weighted_precision), "weighted_recall": float(weighted_recall),
    }

def compute_classification_report(
    y_true, y_pred, class_names=None, num_classes: int = NUM_CLASSES
) -> dict:
    """Return per-class, macro, and weighted metrics."""
    names = _resolve_class_names(class_names, num_classes)
    confusion = compute_confusion_matrix(y_true, y_pred, num_classes)
    return _report_from_confusion(confusion, names)

def _top_confusions_from_matrix(confusion, names, top_n):
    """Return the top_n wrong class pairs from a confusion matrix."""
    pairs = []
    for true_index in range(len(names)):
        for predicted_index in range(len(names)):
            count = int(confusion[true_index, predicted_index])
            if true_index != predicted_index and count > 0:
                pairs.append({
                    "true_index": true_index, "true_name": names[true_index],
                    "predicted_index": predicted_index, "predicted_name": names[predicted_index],
                    "count": count,
                })
    pairs.sort(key=lambda item: (
        -item["count"], item["true_index"], item["predicted_index"]
    ))
    return pairs[:top_n]

def get_top_confusions(
    y_true, y_pred, top_n: int = 5, class_names=None, num_classes: int = NUM_CLASSES
) -> list:
    """Return the most frequent wrong true/predicted class pairs."""
    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    names = _resolve_class_names(class_names, num_classes)
    confusion = compute_confusion_matrix(y_true, y_pred, num_classes)
    return _top_confusions_from_matrix(confusion, names, top_n)

def evaluate_predictions(
    y_true, y_pred, class_names=None, num_classes: int = NUM_CLASSES
) -> dict:
    """Evaluate predictions using one confusion matrix."""
    true_idx = _to_class_indices(y_true, num_classes)
    pred_idx = _to_class_indices(y_pred, num_classes)
    if len(true_idx) != len(pred_idx) or len(true_idx) == 0:
        raise ValueError("Need matching, non-empty labels.")
    names = _resolve_class_names(class_names, num_classes)
    confusion = compute_confusion_matrix(true_idx, pred_idx, num_classes)
    return {
        "accuracy": float(np.mean(true_idx == pred_idx)), "confusion_matrix": confusion,
        "classification_report": _report_from_confusion(confusion, names),
        "top_confusions": _top_confusions_from_matrix(confusion, names, 5),
        "num_samples": int(len(true_idx)),
    }

def format_evaluation_summary(evaluation: dict) -> str:
    """Format evaluate_predictions() output as readable text."""
    report = evaluation["classification_report"]
    lines = [
        "=" * 60, "EVALUATION SUMMARY", "=" * 60,
        f"Samples         : {evaluation['num_samples']}",
        f"Accuracy        : {evaluation['accuracy']:.4f}",
        f"Macro Precision : {report['macro_precision']:.4f}",
        f"Macro Recall    : {report['macro_recall']:.4f}",
        f"Macro F1        : {report['macro_f1']:.4f}",
        f"Weighted F1     : {report['weighted_f1']:.4f}",
        "-" * 60, "Per-class metrics:",
    ]
    for item in report["per_class"]:
        lines.append(
            f"{item['class_name']:>4} | precision={item['precision']:.4f} | "
            f"recall={item['recall']:.4f} | f1={item['f1']:.4f} | "
            f"support={item['support']}"
        )
    lines += ["-" * 60, "Top 5 confusions (true -> predicted):"]
    if not evaluation["top_confusions"]:
        lines.append("  None")
    for item in evaluation["top_confusions"]:
        lines.append(
            f"  {item['true_name']} -> {item['predicted_name']}: {item['count']}"
        )
    lines.append("=" * 60)
    return "\n".join(lines)

def load_and_prepare_data(
    data_dir, val_ratio: float = 0.15, seed: int = 42, norm_mode: str = "standard"
):
    """Run loading, cleaning, splitting, preprocessing, and normalization."""
    data_dir = Path(data_dir)
    train_path = data_dir / "sign_mnist_train.csv"
    test_path = data_dir / "sign_mnist_test.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    X_train_raw, y_train, X_test_raw, y_test = load_and_clean_csv(
        train_path, test_path
    )
    X_train_raw, y_train, X_val_raw, y_val = stratified_train_val_split(
        X_train_raw, y_train, val_ratio=val_ratio, seed=seed
    )
    stats = fit_stats(X_train_raw, norm_mode)
    return (
        preprocess_batch(X_train_raw, stats), y_train, preprocess_batch(X_val_raw, stats),
        y_val, preprocess_batch(X_test_raw, stats), y_test, list(CLASS_NAMES), stats,
    )
