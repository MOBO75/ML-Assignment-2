"""Data loading, preprocessing, mini-batching, and metrics for Sign MNIST."""

from pathlib import Path

import numpy as np
import pandas as pd


# ======================== DATA PIPELINE ========================

IMG_SHAPE = (28, 28)
NUM_FEATURES = 784
NUM_CLASSES = 24

CLASS_NAMES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y'
]

ORIGINAL_LABEL_VALUES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
]

EPSILON = 1e-8


def _read_single_csv(csv_path):
    """Read a CSV, validate its columns, and remove invalid rows."""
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
    """Map original labels to continuous indices from 0 to 23."""
    label_to_index = {
        old: new for new, old in enumerate(ORIGINAL_LABEL_VALUES)
    }

    remapped = []

    for label in y_original:
        label = int(label)

        if label not in label_to_index:
            raise ValueError(f"Invalid original label: {label}")

        remapped.append(label_to_index[label])

    return np.array(remapped, dtype=np.int64)


def load_and_clean_csv(train_csv_path, test_csv_path):
    """Load and clean the training and testing CSV files."""
    X_train, y_train_original = _read_single_csv(train_csv_path)

    X_train, y_train_original = _remove_training_duplicates(
        X_train, y_train_original
    )

    X_test, y_test_original = _read_single_csv(test_csv_path)

    test_keys = {row.tobytes() for row in X_test}

    keep_train = [
        i for i in range(len(X_train))
        if X_train[i].tobytes() not in test_keys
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
    """Split data while maintaining class proportions."""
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
        X[train_indices].astype(np.float32),
        y[train_indices].astype(np.int64),
        X[val_indices].astype(np.float32),
        y[val_indices].astype(np.int64),
    )


def fit_stats(X_train):
    """Calculate normalization statistics using training data only."""
    X_train = np.asarray(X_train, dtype=np.float32)

    if X_train.ndim != 2 or 0 in X_train.shape:
        raise ValueError("X_train must be a non-empty 2D array.")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train must not contain NaN or Inf.")

    mean = np.mean(X_train, axis=0).astype(np.float32)
    std = np.maximum(np.std(X_train, axis=0), np.float32(EPSILON))

    return {
        "mean": mean,
        "std": std.astype(np.float32)
    }


def preprocess_batch(X, stats):
    """Standardize a batch using previously calculated statistics."""
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain NaN or Inf.")

    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    return ((X - mean) / std).astype(np.float32)


def preprocess_single(x, stats):
    """Normalize one flat or 28x28 grayscale image."""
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
    """Generate aligned mini-batches, including the final smaller batch."""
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


# ======================== EVALUATION METRICS ========================

def _to_class_indices(predictions):
    """Convert class indices or probabilities into class indices."""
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

    if indices.size and (
        np.any(indices < 0) or np.any(indices >= NUM_CLASSES)
    ):
        raise ValueError(f"Class indices must be in 0..{NUM_CLASSES - 1}.")

    return indices


def _validate_predictions(y_true, y_pred):
    """Validate and convert true and predicted labels."""
    true_idx = _to_class_indices(y_true)
    pred_idx = _to_class_indices(y_pred)

    if len(true_idx) != len(pred_idx) or len(true_idx) == 0:
        raise ValueError("Need matching, non-empty labels.")

    return true_idx, pred_idx


def _confusion_matrix_from_indices(true_idx, pred_idx):
    """Build a confusion matrix with true labels as rows."""
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for true_label, predicted_label in zip(true_idx, pred_idx):
        confusion[true_label, predicted_label] += 1

    return confusion


def compute_accuracy(y_true, y_pred):
    """Calculate the fraction of correct predictions."""
    true_idx, pred_idx = _validate_predictions(y_true, y_pred)

    return float(np.mean(true_idx == pred_idx))


def compute_confusion_matrix(y_true, y_pred):
    """Calculate the confusion matrix."""
    true_idx, pred_idx = _validate_predictions(y_true, y_pred)

    return _confusion_matrix_from_indices(true_idx, pred_idx)


def _top_confusions_from_matrix(confusion):
    """Return the five most frequent incorrect predictions."""
    pairs = []

    for true_index in range(NUM_CLASSES):
        for predicted_index in range(NUM_CLASSES):
            count = int(confusion[true_index, predicted_index])

            if true_index != predicted_index and count > 0:
                pairs.append({
                    "true_index": true_index,
                    "true_name": CLASS_NAMES[true_index],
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
    """Load, clean, split, and standardize the dataset."""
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


# ======================== NEURAL NETWORK ========================

class NeuralNetwork:

    def __init__(
        self,
        input_size=784,
        hidden_sizes=(128, 64),
        output_size=24,
        seed=None,
        activation="sigmoid"
    ):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer.")

        if not isinstance(output_size, int) or output_size <= 0:
            raise ValueError("output_size must be a positive integer.")

        if not isinstance(hidden_sizes, (list, tuple)):
            raise ValueError("hidden_sizes must be a list or tuple, e.g. [128, 64].")

        for size in hidden_sizes:
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError("Every hidden layer size must be a positive integer.")

        if not isinstance(activation, str) or activation.lower() not in ("sigmoid", "relu"):
            raise ValueError("activation must be 'sigmoid' or 'relu'.")

        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.activation = activation.lower()

        self.layer_sizes = [input_size] + self.hidden_sizes + [output_size]
        self.num_layers = len(self.layer_sizes) - 1

        rng = np.random.default_rng(seed)

        self.weights = []
        self.biases = []

        for l in range(self.num_layers):
            n_in = self.layer_sizes[l]
            n_out = self.layer_sizes[l + 1]

            std = np.sqrt(2.0 / (n_in + n_out))

            self.weights.append(
                rng.normal(0.0, std, size=(n_in, n_out))
            )

            self.biases.append(np.zeros((1, n_out)))

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def _softmax(z):
        shifted = z - np.max(z, axis=1, keepdims=True)
        exps = np.exp(shifted)

        return exps / np.sum(exps, axis=1, keepdims=True)

    def forward(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(
                f"X must have shape (batch_size, {self.input_size}), got {X.shape}."
            )

        A = [X]
        Z = []

        for l in range(self.num_layers):
            z = A[l] @ self.weights[l] + self.biases[l]
            Z.append(z)

            if l < self.num_layers - 1:
                if self.activation == "relu":
                    A.append(self._relu(z))
                else:
                    A.append(self._sigmoid(z))
            else:
                A.append(self._softmax(z))

        probs = A[-1]
        cache = {"A": A, "Z": Z}

        return probs, cache

    def compute_loss(self, probs, y):
        probs = np.asarray(probs, dtype=float)
        y = np.asarray(y)

        if probs.ndim != 2 or probs.shape[1] != self.output_size:
            raise ValueError(
                f"probs must have shape (batch_size, {self.output_size})."
            )

        if y.shape != (probs.shape[0],):
            raise ValueError(
                f"y must have shape ({probs.shape[0]},), got {y.shape}."
            )

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("y must contain integer class labels.")

        if y.min() < 0 or y.max() >= self.output_size:
            raise ValueError(
                f"Labels must be in 0..{self.output_size - 1}."
            )

        eps = 1e-12
        safe_probs = np.clip(probs, eps, 1.0)
        correct_probs = safe_probs[np.arange(len(y)), y]

        return float(-np.mean(np.log(correct_probs)))

    def _sigmoid_derivative(self, z):
        s = self._sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def _relu_derivative(z):
        return (z > 0).astype(float)

    def activation_derivative(self, z):
        """Calculate the derivative of the selected hidden activation."""
        name = str(getattr(self, "activation", "sigmoid")).lower()

        if name == "sigmoid":
            return self._sigmoid_derivative(z)

        if name == "relu":
            return self._relu_derivative(z)

        raise ValueError("activation must be 'sigmoid' or 'relu'.")

    def backward(self, cache, y):
        """Calculate gradients using backpropagation."""
        A = cache["A"]
        Z = cache["Z"]

        y = np.asarray(y)
        m = A[0].shape[0]

        if y.shape != (m,):
            raise ValueError(f"y must have shape ({m},), got {y.shape}.")

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("y must contain integer class labels.")

        if y.min() < 0 or y.max() >= self.output_size:
            raise ValueError(
                f"Labels must be in 0..{self.output_size - 1}."
            )

        dW = [None] * self.num_layers
        db = [None] * self.num_layers

        dZ = A[-1].copy()
        dZ[np.arange(m), y] -= 1.0
        dZ /= m

        for l in range(self.num_layers - 1, -1, -1):
            dW[l] = A[l].T @ dZ
            db[l] = np.sum(dZ, axis=0, keepdims=True)

            if l > 0:
                dA = dZ @ self.weights[l].T
                dZ = dA * self.activation_derivative(Z[l - 1])

        return {"dW": dW, "db": db}



    def predict(self, X, return_probabilities=False):
        """Predict class indices for a batch of already-preprocessed images."""
        probs, _ = self.forward(X)
        predictions = np.argmax(probs, axis=1).astype(np.int64)

        if return_probabilities:
            return predictions, probs

        return predictions

    def update_weights(self, grads, learning_rate=0.01):
        """Update weights and biases using gradient descent."""
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        for l in range(self.num_layers):
            self.weights[l] -= learning_rate * grads["dW"][l]
            self.biases[l] -= learning_rate * grads["db"][l]

# ======================== GRADIENT CHECKING ========================

def gradient_check(
    model, X, y, epsilon=1e-5, max_checks_per_tensor=10, seed=42
):
    """Compare analytical gradients to numerical approximations."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != model.input_size:
        raise ValueError("X must be a non-empty batch with the model input size.")
    if y.shape != (X.shape[0],) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y must contain one integer class index per sample.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if max_checks_per_tensor <= 0:
        raise ValueError("max_checks_per_tensor must be positive.")

    _, cache = model.forward(X)
    analytical = model.backward(cache, y)
    rng = np.random.default_rng(seed)
    results = []

    for parameter_name, parameters, gradients in (
        ("W", model.weights, analytical["dW"]),
        ("b", model.biases, analytical["db"]),
    ):
        for layer_index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
            flat_indices = np.arange(parameter.size)
            if len(flat_indices) > max_checks_per_tensor:
                flat_indices = rng.choice(
                    flat_indices, size=max_checks_per_tensor, replace=False
                )

            numerical_values = []
            analytical_values = []

            for flat_index in flat_indices:
                index = np.unravel_index(int(flat_index), parameter.shape)
                original_value = parameter[index]

                try:
                    parameter[index] = original_value + epsilon
                    plus_probs, _ = model.forward(X)
                    loss_plus = model.compute_loss(plus_probs, y)

                    parameter[index] = original_value - epsilon
                    minus_probs, _ = model.forward(X)
                    loss_minus = model.compute_loss(minus_probs, y)
                finally:
                    parameter[index] = original_value

                numerical_gradient = (loss_plus - loss_minus) / (2.0 * epsilon)
                numerical_values.append(numerical_gradient)
                analytical_values.append(float(gradient[index]))

            numerical_values = np.asarray(numerical_values)
            analytical_values = np.asarray(analytical_values)
            denominator = np.maximum(
                1e-12, np.abs(numerical_values) + np.abs(analytical_values)
            )
            relative_errors = np.abs(
                numerical_values - analytical_values
            ) / denominator

            results.append({
                "parameter": parameter_name,
                "layer": layer_index,
                "checked": int(len(flat_indices)),
                "max_relative_error": float(np.max(relative_errors)),
                "mean_relative_error": float(np.mean(relative_errors)),
            })

    overall_max = max(item["max_relative_error"] for item in results)
    return {
        "passed": overall_max < 1e-5,
        "max_relative_error": overall_max,
        "details": results,
    }


# ======================== TRAINING LOOP ========================

def train_model(
    model, X_train, y_train, X_val, y_val,
    epochs=20, batch_size=64, learning_rate=0.01, seed=42, verbose=True
):
    """Train the model using mini-batch gradient descent."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val)

    if X_train.ndim != 2 or X_train.shape[1] != model.input_size:
        raise ValueError("X_train has an invalid shape.")
    if X_val.ndim != 2 or X_val.shape[1] != model.input_size:
        raise ValueError("X_val has an invalid shape.")
    if y_train.shape != (len(X_train),) or y_val.shape != (len(X_val),):
        raise ValueError("Each sample must have exactly one class label.")
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation sets must not be empty.")
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive.")

    history = {
        "train_loss": [], "train_accuracy": [],
        "val_loss": [], "val_accuracy": [],
    }

    for epoch in range(epochs):
        epoch_seed = None if seed is None else seed + epoch
        for X_batch, y_batch in create_mini_batches(
            X_train, y_train, batch_size=batch_size, shuffle=True, seed=epoch_seed
        ):
            probabilities, cache = model.forward(X_batch)
            gradients = model.backward(cache, y_batch)
            model.update_weights(gradients, learning_rate=learning_rate)

        train_probabilities, _ = model.forward(X_train)
        val_probabilities, _ = model.forward(X_val)

        train_loss = model.compute_loss(train_probabilities, y_train)
        val_loss = model.compute_loss(val_probabilities, y_val)
        train_predictions = np.argmax(train_probabilities, axis=1)
        val_predictions = np.argmax(val_probabilities, axis=1)
        train_accuracy = compute_accuracy(y_train, train_predictions)
        val_accuracy = compute_accuracy(y_val, val_predictions)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if verbose:
            print(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"train_acc={train_accuracy:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_accuracy:.4f}"
            )

    return history


# ======================== FINAL INTEGRATION ========================

def run_experiment(
    data_dir, epochs=20, batch_size=64, learning_rate=0.01,
    hidden_sizes=(128, 64), activation="sigmoid", seed=42,
    run_gradient_check=True
):
    """Load data, optionally check gradients, train, and evaluate the test set."""
    (
        X_train, y_train, X_val, y_val, X_test, y_test,
        class_names, stats,
    ) = load_and_prepare_data(data_dir, seed=seed)


    model = NeuralNetwork(
        input_size=NUM_FEATURES,
        hidden_sizes=hidden_sizes,
        output_size=NUM_CLASSES,
        seed=seed,
        activation=activation,
    )

    check_result = None
    if run_gradient_check:
        check_count = min(4, len(X_train))
        check_result = gradient_check(
            model, X_train[:check_count], y_train[:check_count],
            max_checks_per_tensor=10, seed=seed,
        )
        print("Gradient check:", "PASSED" if check_result["passed"] else "CHECK FAILED")
        print("Maximum relative error:", check_result["max_relative_error"])

    history = train_model(
        model, X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed,
    )

    test_predictions, test_probabilities = model.predict(
        X_test, return_probabilities=True
    )
    test_results = evaluate_predictions(y_test, test_predictions)

    print(f"Test accuracy: {test_results['accuracy']:.4f}")
    print("Top confusions:", test_results["top_confusions"])

    return {
        "model": model,
        "history": history,
        "gradient_check": check_result,
        "test_results": test_results,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "class_names": class_names,
        "stats": stats,
    }


def predict_image(model, image, stats, class_names=CLASS_NAMES):
    """Predict one raw 28x28 or flat 784-pixel image, print its class, and return it."""
    processed = preprocess_single(image, stats)
    class_index = int(model.predict(processed.reshape(1, -1))[0])
    predicted_class = class_names[class_index]
    print(f"Predicted Sign: {predicted_class}")
    return predicted_class



def get_positive_integer(message):
    while True:
        try:
            value = int(input(message))

            if value > 0:
                return value

            print("Please enter a positive number.")

        except ValueError:
            print("Invalid input. Please enter an integer.")


def get_user_configuration():
    print("\n===== Neural Network Configuration =====")

    num_hidden_layers = get_positive_integer(
        "Enter number of hidden layers: "
    )

    hidden_sizes = []

    for i in range(num_hidden_layers):
        neurons = get_positive_integer(
            f"Enter number of neurons in hidden layer {i + 1}: "
        )

        hidden_sizes.append(neurons)

    while True:
        activation = input(
            "Choose activation function (sigmoid/relu): "
        ).strip().lower()

        if activation in ("sigmoid", "relu"):
            break

        print("Invalid choice. Enter sigmoid or relu.")

    return tuple(hidden_sizes), activation


if __name__ == "__main__":

    DATA_DIR = Path("./data")

    hidden_sizes, activation = get_user_configuration()

    print("\n===== Starting Training =====")
    print("Hidden layers:", hidden_sizes)
    print("Activation function:", activation)

    results = run_experiment(
        data_dir=DATA_DIR,
        epochs=50,
        batch_size=64,
        learning_rate=0.01,
        hidden_sizes=hidden_sizes,
        activation=activation,
        seed=42,
        run_gradient_check=True,
    )

    sample = pd.read_csv(DATA_DIR / "sign_mnist_test.csv", nrows=1)

    predict_image(
        results["model"],
        sample.iloc[0, 1:].to_numpy(),
        results["stats"],
    )