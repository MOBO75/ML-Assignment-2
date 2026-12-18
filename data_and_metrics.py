"""Data loading, preprocessing, mini-batching, and metrics for Sign MNIST."""

from pathlib import Path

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


def _read_single_csv(csv_path):
    """Read one CSV, check its schema, and remove invalid rows."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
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

    if not valid.any():
        raise ValueError(f"{path.name} has no valid rows after cleaning.")
    return pixels[valid].astype(np.float32), labels[valid].astype(np.int64)


def _remove_training_duplicates(X, y):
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
    for index in range(len(X)):
        key = X[index].tobytes()
        if key in conflicts or key in seen:
            continue
        seen.add(key)
        kept.append(index)

    kept = np.array(kept, dtype=np.int64)
    return X[kept], y[kept]


def _remap_labels(y_original):
    """Map original labels 0..8 and 10..24 to indices 0..23."""
    label_to_index = {old: new for new, old in enumerate(ORIGINAL_LABEL_VALUES)}
    remapped = []
    for label in y_original:
        label = int(label)
        if label not in label_to_index:
            raise ValueError(f"Invalid original label: {label}")
        remapped.append(label_to_index[label])
    return np.array(remapped, dtype=np.int64)


def load_and_clean_csv(train_csv_path, test_csv_path):
    """Load and clean the CSVs and return raw float32 pixels and labels."""
    X_train, y_train_original = _read_single_csv(train_csv_path)
    X_train, y_train_original = _remove_training_duplicates(
        X_train, y_train_original
    )
    X_test, y_test_original = _read_single_csv(test_csv_path)

    # Remove train/test overlaps from TRAIN only; keep the test set untouched.
    test_keys = {row.tobytes() for row in X_test}
    keep_train = [
        i for i in range(len(X_train)) if X_train[i].tobytes() not in test_keys
    ]
    if len(keep_train) != len(X_train):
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


def stratified_train_val_split(X, y, val_ratio=0.15, seed=42):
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


def fit_stats(X_train):
    """Fit standardization statistics on training data only."""
    X_train = np.asarray(X_train, dtype=np.float32)
    if X_train.ndim != 2 or 0 in X_train.shape:
        raise ValueError("X_train must be a non-empty 2D array.")
    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train must not contain NaN or Inf.")
    mean = np.mean(X_train, axis=0).astype(np.float32)
    std = np.maximum(np.std(X_train, axis=0), np.float32(EPSILON))
    return {"mean": mean, "std": std.astype(np.float32)}


def preprocess_batch(X, stats):
    """Normalize a non-empty 2D batch using statistics from fit_stats()."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain NaN or Inf.")
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return ((X - mean) / std).astype(np.float32)


def preprocess_single(x, stats):
    """Normalize one flat (784,) or grayscale (28, 28) image."""
    array = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError("Image must not contain NaN or Inf.")
    if array.size and (array.min() < 0 or array.max() > 255):
        raise ValueError("Image pixels must be between 0 and 255.")
    if array.ndim == 1 and array.shape[0] == NUM_FEATURES:
        flat = array
    elif array.ndim == 2 and array.shape == IMG_SHAPE:
        flat = array.reshape(-1)
    else:
        raise ValueError(f"Expected (784,) or (28, 28); got {array.shape}.")
    return preprocess_batch(flat.reshape(1, -1), stats)[0].astype(np.float32)


def create_mini_batches(X, y, batch_size=64, shuffle=True, seed=None):
    """Yield aligned mini-batches, including the final smaller batch."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")
    if len(X) != len(y) or len(X) == 0:
        raise ValueError("X and y must have the same non-zero number of samples.")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    indices = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(X), batch_size):
        batch_indices = indices[start:start + batch_size]
        yield X[batch_indices], y[batch_indices]


def _to_class_indices(predictions):
    """Convert class indices or a probability matrix to 1D int64 indices."""
    array = np.asarray(predictions)
    if array.ndim == 2:
        if array.shape[1] != NUM_CLASSES:
            raise ValueError(f"Prediction matrix needs {NUM_CLASSES} columns.")
        if not np.all(np.isfinite(array)):
            raise ValueError("Predictions contain NaN or Inf.")
        return np.argmax(array, axis=1).astype(np.int64)
    if array.ndim != 1:
        raise ValueError(f"Unsupported prediction shape {array.shape}.")
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError("Predictions contain NaN or Inf.")
    indices = array.astype(np.int64)
    if indices.size and (np.any(indices < 0) or np.any(indices >= NUM_CLASSES)):
        raise ValueError(f"Class indices must be in 0..{NUM_CLASSES - 1}.")
    return indices


def _validate_predictions(y_true, y_pred):
    """Convert labels and reject empty or mismatched prediction arrays."""
    true_idx = _to_class_indices(y_true)
    pred_idx = _to_class_indices(y_pred)
    if len(true_idx) != len(pred_idx) or len(true_idx) == 0:
        raise ValueError("Need matching, non-empty labels.")
    return true_idx, pred_idx


def _confusion_matrix_from_indices(true_idx, pred_idx):
    """Build a confusion matrix from validated class indices."""
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for true_label, predicted_label in zip(true_idx, pred_idx):
        confusion[true_label, predicted_label] += 1
    return confusion


def compute_accuracy(y_true, y_pred):
    """Return the fraction of correct predictions."""
    true_idx, pred_idx = _validate_predictions(y_true, y_pred)
    return float(np.mean(true_idx == pred_idx))


def compute_confusion_matrix(y_true, y_pred):
    """Return a matrix with rows=true class and columns=predicted class."""
    true_idx, pred_idx = _validate_predictions(y_true, y_pred)
    return _confusion_matrix_from_indices(true_idx, pred_idx)


def _top_confusions_from_matrix(confusion):
    """Return the five most frequent wrong true/predicted class pairs."""
    pairs = []
    for true_index in range(NUM_CLASSES):
        for predicted_index in range(NUM_CLASSES):
            count = int(confusion[true_index, predicted_index])
            if true_index != predicted_index and count > 0:
                pairs.append({
                    "true_index": true_index, "true_name": CLASS_NAMES[true_index],
                    "predicted_index": predicted_index,
                    "predicted_name": CLASS_NAMES[predicted_index],
                    "count": count,
                })
    pairs.sort(key=lambda item: (
        -item["count"], item["true_index"], item["predicted_index"]
    ))
    return pairs[:5]


def evaluate_predictions(y_true, y_pred):
    """Return accuracy, confusion matrix, top confusions, and sample count."""
    true_idx, pred_idx = _validate_predictions(y_true, y_pred)
    confusion = _confusion_matrix_from_indices(true_idx, pred_idx)
    return {
        "accuracy": float(np.mean(true_idx == pred_idx)),
        "confusion_matrix": confusion,
        "top_confusions": _top_confusions_from_matrix(confusion),
        "num_samples": int(len(true_idx)),
    }


def load_and_prepare_data(data_dir, val_ratio=0.15, seed=42):
    """Run loading, cleaning, splitting, and standardization."""
    data_dir = Path(data_dir)
    train_path = data_dir / "sign_mnist_train.csv"
    test_path = data_dir / "sign_mnist_test.csv"

    X_train_raw, y_train, X_test_raw, y_test = load_and_clean_csv(
        train_path, test_path
    )
    X_train_raw, y_train, X_val_raw, y_val = stratified_train_val_split(
        X_train_raw, y_train, val_ratio=val_ratio, seed=seed
    )
    stats = fit_stats(X_train_raw)
    return (
        preprocess_batch(X_train_raw, stats), y_train,
        preprocess_batch(X_val_raw, stats), y_val,
        preprocess_batch(X_test_raw, stats), y_test,
        list(CLASS_NAMES), stats,
    )
