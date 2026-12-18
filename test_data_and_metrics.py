"""Self-tests for data_and_metrics.py using temporary synthetic data."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import data_and_metrics as dm


if __name__ == "__main__":
    print("Running data_and_metrics tests...")

    def expect_value_error(call, label):
        try:
            call()
        except ValueError:
            return
        raise AssertionError(f"{label} must raise ValueError.")

    rng = np.random.default_rng(123)
    temp_dir = Path(__file__).resolve().parent / "_data_metrics_test_tmp"
    temp_dir.mkdir(exist_ok=True)
    try:
        columns = ["label"] + [f"pixel{i + 1}" for i in range(dm.NUM_FEATURES)]

        # 20 clean training images per class (480 rows).
        train_rows = []
        for label in dm.ORIGINAL_LABEL_VALUES:
            for _ in range(20):
                pixels = rng.integers(0, 256, size=dm.NUM_FEATURES)
                train_rows.append([label] + pixels.tolist())
        # Exact duplicate, conflicting duplicates, and invalid rows.
        train_rows.append(list(train_rows[0]))
        conflict_pixels = [17] * dm.NUM_FEATURES
        train_rows.append([dm.ORIGINAL_LABEL_VALUES[0]] + conflict_pixels)
        train_rows.append([dm.ORIGINAL_LABEL_VALUES[1]] + conflict_pixels)
        bad = list(train_rows[0]); bad[50] = np.nan; train_rows.append(bad)
        bad = list(train_rows[1]); bad[100] = 300; train_rows.append(bad)
        bad = list(train_rows[2]); bad[101] = -1; train_rows.append(bad)
        train_rows.append([9] + [10] * dm.NUM_FEATURES)
        bad = list(train_rows[3]); bad[20] = "bad"; train_rows.append(bad)
        bad = list(train_rows[4]); bad[0] = np.nan; train_rows.append(bad)

        # 5 clean test images per class, plus one copied training image.
        test_rows = []
        for label in dm.ORIGINAL_LABEL_VALUES:
            for _ in range(5):
                pixels = rng.integers(0, 256, size=dm.NUM_FEATURES)
                test_rows.append([label] + pixels.tolist())
        test_rows.append(list(train_rows[0]))
        train_csv = temp_dir / "sign_mnist_train.csv"
        test_csv = temp_dir / "sign_mnist_test.csv"
        pd.DataFrame(train_rows, columns=columns).to_csv(train_csv, index=False)
        pd.DataFrame(test_rows, columns=columns).to_csv(test_csv, index=False)

        # 1. Cleaning, deduplication, overlap removal from train only.
        X_train_raw, y_train, X_test_raw, y_test = dm.load_and_clean_csv(train_csv, test_csv)
        assert X_train_raw.shape == (479, dm.NUM_FEATURES) and X_test_raw.shape == (121, dm.NUM_FEATURES)
        assert y_train.shape == (479,) and y_test.shape == (121,)
        assert X_train_raw.dtype == np.float32 and y_train.dtype == np.int64
        assert X_test_raw.dtype == np.float32 and y_test.dtype == np.int64
        assert np.all(np.isfinite(X_train_raw)) and np.all(np.isfinite(X_test_raw))
        assert X_train_raw.min() >= 0 and X_train_raw.max() <= 255
        assert X_test_raw.min() >= 0 and X_test_raw.max() <= 255
        assert set(np.unique(y_train)) == set(range(dm.NUM_CLASSES)) and set(np.unique(y_test)) == set(range(dm.NUM_CLASSES))
        assert y_train.min() == 0 and y_train.max() == dm.NUM_CLASSES - 1
        train_keys = [row.tobytes() for row in X_train_raw]
        test_keys = [row.tobytes() for row in X_test_raw]
        conflict_key = np.array(conflict_pixels, dtype=np.float32).tobytes()
        assert len(set(train_keys)) == len(train_keys)
        assert conflict_key not in set(train_keys)
        assert len(set(train_keys).intersection(test_keys)) == 0
        overlap_key = X_test_raw[-1].tobytes()
        assert overlap_key in set(test_keys) and overlap_key not in set(train_keys)
        assert dm.load_and_clean_csv(train_csv)[0].shape == (480, dm.NUM_FEATURES)
        print("PASS: loading, cleaning, duplicates, overlap, mapping")

        # 2. Schema and missing-file checks.
        bad_csv = temp_dir / "bad_schema.csv"
        pd.DataFrame(np.zeros((2, 10))).to_csv(bad_csv, index=False)
        try:
            dm.load_and_clean_csv(bad_csv)
            raise AssertionError("Bad schema must raise ValueError.")
        except ValueError:
            pass
        try:
            dm.load_and_prepare_data(temp_dir / "missing_dir")
            raise AssertionError("Missing dataset must raise FileNotFoundError.")
        except FileNotFoundError:
            pass
        print("PASS: schema and missing-file validation")

        # 3. Stratified train/validation split.
        split_X = np.zeros((480, 4), dtype=np.float32)
        split_X[:, 0] = np.arange(480)
        split_y = np.repeat(np.arange(dm.NUM_CLASSES), 20)
        sX_train, sy_train, sX_val, sy_val = dm.stratified_train_val_split(
            split_X, split_y, val_ratio=0.15, seed=42
        )
        _, sy_train2, sX_val2, sy_val2 = dm.stratified_train_val_split(
            split_X, split_y, val_ratio=0.15, seed=42
        )
        assert len(sX_train) == 408 and len(sX_val) == 72
        assert np.array_equal(sy_train, sy_train2) and np.array_equal(sy_val, sy_val2)
        assert np.array_equal(sX_val[:, 0], sX_val2[:, 0])
        for label in range(dm.NUM_CLASSES):
            assert np.sum(sy_val == label) == 3 and np.sum(sy_train == label) == 17
        train_ids = set(sX_train[:, 0].astype(int).tolist())
        val_ids = set(sX_val[:, 0].astype(int).tolist())
        assert not train_ids.intersection(val_ids)
        assert len(train_ids) + len(val_ids) == 480
        print("PASS: stratified train/validation split")

        # 4. Preprocessing modes and preprocess_single inputs.
        data = rng.integers(0, 256, size=(50, dm.NUM_FEATURES)).astype(np.float32)
        data[:, 0] = 5.0  # Constant column tests epsilon handling.
        stats_std = dm.fit_stats(data, "standard")
        std_batch = dm.preprocess_batch(data, stats_std)
        assert std_batch.shape == data.shape and std_batch.dtype == np.float32
        assert np.all(np.isfinite(std_batch))
        assert np.allclose(std_batch[:, 1:].mean(axis=0), 0.0, atol=1e-4)
        assert np.allclose(std_batch[:, 1:].std(axis=0), 1.0, atol=1e-3)
        assert np.allclose(std_batch[:, 0], 0.0)
        assert dm.preprocess_single(data[0], stats_std).dtype == np.float32
        assert np.allclose(dm.preprocess_single(data[0], stats_std), std_batch[0], atol=1e-6)
        stats_mm = dm.fit_stats(data, "minmax")
        mm_batch = dm.preprocess_batch(data, stats_mm)
        assert mm_batch.dtype == np.float32 and np.all(np.isfinite(mm_batch))
        assert mm_batch.min() >= 0.0 and mm_batch.max() <= 1.0 + 1e-6
        assert np.allclose(mm_batch[:, 0], 0.0)
        assert np.allclose(dm.preprocess_single(data[0], stats_mm), mm_batch[0], atol=1e-6)
        sample_flat = data[0]
        sample_gray = sample_flat.reshape(dm.IMG_SHAPE)
        assert np.allclose(dm.preprocess_single(sample_gray, stats_std), std_batch[0], atol=1e-6)
        gray_u8 = sample_gray.astype(np.uint8)
        rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
        rgba = np.concatenate([rgb, np.full(dm.IMG_SHAPE + (1,), 255, dtype=np.uint8)], axis=-1)
        expected_gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32).reshape(-1)
        expected_batch = dm.preprocess_batch(expected_gray.reshape(1, -1), stats_std)[0]
        assert np.allclose(dm.preprocess_single(rgb, stats_std), expected_batch, atol=1e-6)
        assert np.allclose(dm.preprocess_single(rgba, stats_std), expected_batch, atol=1e-6)
        image_path = temp_dir / "sample_rgb.png"
        Image.fromarray(rgb).save(image_path)
        assert np.allclose(dm.preprocess_single(image_path, stats_std), expected_batch, atol=1e-6)
        assert np.allclose(dm.preprocess_single(str(image_path), stats_std), expected_batch, atol=1e-6)
        scaled_batch = dm.preprocess_batch(sample_flat.reshape(1, -1), stats_std, scale_255=True)[0]
        assert np.allclose(dm.preprocess_single(sample_flat, stats_std, scale_255=True), scaled_batch, atol=1e-6)
        scaled_path = dm.preprocess_batch(expected_gray.reshape(1, -1), stats_std, scale_255=True)[0]
        assert np.allclose(dm.preprocess_single(image_path, stats_std, scale_255=True), scaled_path, atol=1e-6)
        try:
            dm.fit_stats(data, "unknown")
            raise AssertionError("Invalid norm_mode must raise ValueError.")
        except ValueError:
            pass
        print("PASS: preprocessing, image inputs, scale_255, consistency")

        # 5. Mini-batches.
        mb_X = np.zeros((103, 4), dtype=np.float32)
        mb_X[:, 0] = np.arange(103)
        mb_y = np.arange(103, dtype=np.int64)
        ordered = list(dm.create_mini_batches(mb_X, mb_y, batch_size=32, shuffle=False))
        assert [len(b[1]) for b in ordered] == [32, 32, 32, 7]
        assert np.array_equal(np.concatenate([b[1] for b in ordered]), np.arange(103))
        shuffled = list(dm.create_mini_batches(mb_X, mb_y, 32, True, 99))
        assert [len(b[1]) for b in shuffled] == [32, 32, 32, 7]
        shuffled_y = np.concatenate([b[1] for b in shuffled])
        assert np.array_equal(np.sort(shuffled_y), np.arange(103))
        assert len(set(shuffled_y.tolist())) == 103
        for batch_X, batch_y in shuffled:
            assert np.array_equal(batch_X[:, 0].astype(int), batch_y)
        shuffled2 = list(dm.create_mini_batches(mb_X, mb_y, 32, True, 99))
        for a, b in zip(shuffled, shuffled2):
            assert np.array_equal(a[1], b[1])
        print("PASS: mini-batch completeness, shuffling, alignment")

        # 6. Evaluation metrics.
        y_true = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        y_pred = np.array([0, 1, 1, 1, 2, 0, 2], dtype=np.int64)
        assert np.array_equal(dm._to_class_indices(y_pred), y_pred)
        one_hot = dm.one_hot_encode(y_pred, num_classes=3)
        assert one_hot.shape == (7, 3) and one_hot.dtype == np.float32
        assert np.allclose(one_hot.sum(axis=1), 1.0)
        assert np.array_equal(dm._to_class_indices(one_hot), y_pred)
        assert dm.one_hot_encode(np.array([0, 23])).shape == (2, dm.NUM_CLASSES)
        acc = dm.compute_accuracy(y_true, y_pred, num_classes=3)
        assert np.isclose(acc, 5.0 / 7.0)
        assert np.isclose(dm.compute_accuracy(y_true, one_hot, num_classes=3), 5.0 / 7.0)
        probs = np.full((7, 3), 0.1, dtype=np.float32)
        probs[np.arange(7), y_pred] = 0.8
        assert np.isclose(dm.compute_accuracy(y_true, probs, num_classes=3), 5.0 / 7.0)
        cm = dm.compute_confusion_matrix(y_true, y_pred, num_classes=3)
        expected_cm = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 2]], dtype=np.int64)
        assert np.array_equal(cm, expected_cm)
        report = dm.compute_classification_report(
            y_true, y_pred, class_names=["A", "B", "C"], num_classes=3
        )
        expected_rows = [(0.5, 0.5, 0.5), (2 / 3, 1.0, 0.8), (1.0, 2 / 3, 0.8)]
        for item, (precision, recall, f1) in zip(report["per_class"], expected_rows):
            assert np.isclose(item["precision"], precision)
            assert np.isclose(item["recall"], recall)
            assert np.isclose(item["f1"], f1)
        assert np.isclose(report["macro_precision"], (0.5 + 2 / 3 + 1.0) / 3.0)
        assert np.isclose(report["macro_recall"], (0.5 + 1.0 + 2 / 3) / 3.0)
        assert np.isclose(report["macro_f1"], 0.7)
        assert np.isclose(report["weighted_f1"], 5.0 / 7.0)
        assert np.isclose(report["weighted_precision"], (0.5 * 2 + (2 / 3) * 2 + 1.0 * 3) / 7.0)
        assert np.isclose(report["weighted_recall"], (0.5 * 2 + 1.0 * 2 + (2 / 3) * 3) / 7.0)
        top = dm.get_top_confusions(y_true, y_pred, 5, ["A", "B", "C"], 3)
        assert len(top) == 2 and top[0]["count"] == 1
        evaluation = dm.evaluate_predictions(
            y_true, one_hot, class_names=["A", "B", "C"], num_classes=3
        )
        assert evaluation["num_samples"] == 7
        assert np.isclose(evaluation["accuracy"], 5.0 / 7.0)
        assert np.array_equal(evaluation["confusion_matrix"], expected_cm)
        summary = dm.format_evaluation_summary(evaluation)
        assert "EVALUATION SUMMARY" in summary and "Accuracy" in summary and "0.7143" in summary
        print("PASS: accuracy, confusion, report, top confusions, summary")

        # 7. Full pipeline.
        X_train, y_tr, X_val, y_val, X_test, y_te, names, stats = dm.load_and_prepare_data(
            temp_dir, val_ratio=0.15, seed=42, norm_mode="standard"
        )
        assert names == dm.CLASS_NAMES and len(names) == dm.NUM_CLASSES
        assert X_train.shape == (407, dm.NUM_FEATURES) and X_val.shape == (72, dm.NUM_FEATURES) and X_test.shape == (121, dm.NUM_FEATURES)
        assert y_tr.shape == (407,) and y_val.shape == (72,) and y_te.shape == (121,)
        for arr in (X_train, X_val, X_test):
            assert arr.dtype == np.float32 and np.all(np.isfinite(arr))
        for arr in (y_tr, y_val, y_te):
            assert arr.dtype == np.int64
        for label in range(dm.NUM_CLASSES):
            assert np.sum(y_val == label) == 3
            assert np.sum(y_tr == label) == (16 if label == 0 else 17)
        raw_split_train, _, _, _ = dm.stratified_train_val_split(
            X_train_raw, y_train, val_ratio=0.15, seed=42
        )
        expected_stats = dm.fit_stats(raw_split_train, "standard")
        assert np.allclose(stats["mean"], expected_stats["mean"])
        assert np.allclose(stats["std"], expected_stats["std"])
        assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-4)
        assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-3)
        mm_train, _, mm_val, _, mm_test, _, _, mm_stats = dm.load_and_prepare_data(
            temp_dir, val_ratio=0.15, seed=42, norm_mode="minmax"
        )
        assert mm_stats["norm_mode"] == "minmax"
        assert all(a.dtype == np.float32 for a in (mm_train, mm_val, mm_test))
        assert np.all(np.isfinite(mm_train))
        assert mm_train.min() >= -1e-6 and mm_train.max() <= 1.0 + 1e-6
        print("PASS: full load_and_prepare_data pipeline (standard + minmax)")

        # 8. Preprocessing input and statistics validation.
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((0, dm.NUM_FEATURES), dtype=np.float32), stats_std),
            "empty batch (0, 784)",
        )
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((0, 2), dtype=np.float32), stats_std),
            "empty batch (0, 2)",
        )
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((2,), dtype=np.float32), stats_std),
            "1D batch",
        )
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((1, 3), dtype=np.float32), stats_std),
            "feature mismatch",
        )
        bad_stats_cases = [
            {"norm_mode": "standard", "mean": np.full(dm.NUM_FEATURES, np.nan, dtype=np.float32), "std": np.ones(dm.NUM_FEATURES, dtype=np.float32)},
            {"norm_mode": "standard", "mean": np.zeros(dm.NUM_FEATURES, dtype=np.float32), "std": np.zeros(dm.NUM_FEATURES, dtype=np.float32)},
            {"norm_mode": "standard", "mean": np.zeros(dm.NUM_FEATURES, dtype=np.float32)},
            {"norm_mode": "minmax", "min": np.zeros(dm.NUM_FEATURES, dtype=np.float32), "max": np.full(dm.NUM_FEATURES, np.inf, dtype=np.float32)},
            {"norm_mode": "minmax", "min": np.ones(dm.NUM_FEATURES, dtype=np.float32), "max": np.zeros(dm.NUM_FEATURES, dtype=np.float32)},
            {"norm_mode": "minmax", "min": np.zeros(dm.NUM_FEATURES, dtype=np.float32)},
            {"norm_mode": "unknown", "min": np.zeros(dm.NUM_FEATURES), "max": np.ones(dm.NUM_FEATURES)},
            {"mean": np.zeros(dm.NUM_FEATURES)},
        ]
        for index, bad_stats in enumerate(bad_stats_cases):
            expect_value_error(
                lambda s=bad_stats: dm.preprocess_batch(np.zeros((1, dm.NUM_FEATURES), dtype=np.float32), s),
                f"invalid stats case {index}",
            )
        for bad_shape in ((783,), (27, 28), (28, 28, 2)):
            expect_value_error(
                lambda s=bad_shape: dm.preprocess_single(np.zeros(s, dtype=np.float32), stats_std),
                f"image shape {bad_shape}",
            )
        for bad_value in (-1.0, 300.0):
            for shape in ((dm.NUM_FEATURES,), dm.IMG_SHAPE, dm.IMG_SHAPE + (3,), dm.IMG_SHAPE + (4,)):
                expect_value_error(
                    lambda s=shape, v=bad_value: dm.preprocess_single(np.full(s, v, dtype=np.float32), stats_std),
                    f"pixel {bad_value} for shape {shape}",
                )
        for bad_value in (np.nan, np.inf):
            for shape in ((dm.NUM_FEATURES,), dm.IMG_SHAPE, dm.IMG_SHAPE + (3,), dm.IMG_SHAPE + (4,)):
                expect_value_error(
                    lambda s=shape, v=bad_value: dm.preprocess_single(np.full(s, v, dtype=np.float32), stats_std),
                    f"non-finite value for shape {shape}",
                )
        try:
            dm.preprocess_single(temp_dir / "missing_image.png", stats_std)
            raise AssertionError("Missing image path must raise FileNotFoundError.")
        except FileNotFoundError:
            pass
        valid_batch = rng.integers(0, 256, size=(4, dm.NUM_FEATURES)).astype(np.float32)
        assert np.all(np.isfinite(dm.preprocess_batch(valid_batch, stats_std)))
        assert np.allclose(
            dm.preprocess_single(valid_batch[0], stats_std),
            dm.preprocess_batch(valid_batch[:1], stats_std)[0],
            atol=1e-6,
        )
        print("PASS: preprocessing input and statistics validation")

        # 9. Mini-batch validation and drop_last.
        mb_X = np.zeros((10, 4), dtype=np.float32)
        mb_X[:, 0] = np.arange(10)
        mb_y = np.arange(10, dtype=np.int64)
        expect_value_error(
            lambda: list(dm.create_mini_batches(np.zeros((10,), dtype=np.float32), mb_y, 4)),
            "1D X",
        )
        expect_value_error(
            lambda: list(dm.create_mini_batches(mb_X, np.zeros((10, 1), dtype=np.int64), 4)),
            "2D y",
        )
        expect_value_error(
            lambda: list(dm.create_mini_batches(mb_X, mb_y[:-1], 4)),
            "mismatched X/y lengths",
        )
        expect_value_error(
            lambda: list(dm.create_mini_batches(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), 4)),
            "empty mini-batch input",
        )
        for bad_size in (0, -1, 2.5, True, False):
            expect_value_error(
                lambda s=bad_size: list(dm.create_mini_batches(mb_X, mb_y, s)),
                f"batch_size {bad_size!r}",
            )
        generator = dm.create_mini_batches(mb_X, mb_y, 4)
        assert hasattr(generator, "__iter__") and hasattr(generator, "__next__")

        kept = list(dm.create_mini_batches(mb_X, mb_y, 4, False, None, drop_last=False))
        assert [len(batch_y) for _, batch_y in kept] == [4, 4, 2]
        assert np.array_equal(np.concatenate([batch_y for _, batch_y in kept]), mb_y)
        for batch_X, batch_y in kept:
            assert np.array_equal(batch_X[:, 0].astype(int), batch_y)
        dropped = list(dm.create_mini_batches(mb_X, mb_y, 4, False, None, drop_last=True))
        assert [len(batch_y) for _, batch_y in dropped] == [4, 4]
        assert np.array_equal(np.concatenate([batch_y for _, batch_y in dropped]), mb_y[:8])
        exact = list(dm.create_mini_batches(mb_X[:8], mb_y[:8], 4, False, None, drop_last=True))
        assert [len(batch_y) for _, batch_y in exact] == [4, 4]
        shuffled_a = list(dm.create_mini_batches(mb_X, mb_y, 3, True, 7, drop_last=True))
        shuffled_b = list(dm.create_mini_batches(mb_X, mb_y, 3, True, 7, drop_last=True))
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(shuffled_a, shuffled_b))
        assert [len(batch_y) for _, batch_y in shuffled_a] == [3, 3, 3]
        assert all(np.array_equal(batch_X[:, 0].astype(int), batch_y) for batch_X, batch_y in shuffled_a)
        print("PASS: mini-batch validation, drop_last, alignment, reproducibility")

        # 10. Evaluation input validation and 24-class coverage.
        empty = np.array([], dtype=np.int64)
        for metric in (
            dm.compute_accuracy,
            dm.compute_confusion_matrix,
            dm.compute_classification_report,
            dm.get_top_confusions,
            dm.evaluate_predictions,
        ):
            expect_value_error(lambda m=metric: m(empty, empty), f"{metric.__name__} empty")
            expect_value_error(
                lambda m=metric: m(np.array([0, 1]), np.array([0])),
                f"{metric.__name__} mismatched",
            )
        expect_value_error(lambda: dm.compute_accuracy([-1], [0]), "negative label")
        expect_value_error(lambda: dm.compute_confusion_matrix([24], [0]), "out-of-range label")
        expect_value_error(lambda: dm.compute_classification_report([0], [24]), "out-of-range prediction")
        expect_value_error(lambda: dm.get_top_confusions([0], [1.5]), "non-integer label")
        expect_value_error(lambda: dm.evaluate_predictions([np.nan], [0]), "NaN label")
        expect_value_error(lambda: dm.compute_accuracy([0], [np.inf]), "Inf prediction")
        expect_value_error(lambda: dm._to_class_indices([24]), "unbounded class index")
        expect_value_error(lambda: dm._resolve_class_names(None, 25), "num_classes above 24")
        expect_value_error(
            lambda: dm.compute_classification_report([0], [0], num_classes=25),
            "report with 25 classes",
        )
        expect_value_error(lambda: dm.compute_accuracy([0], np.zeros((1, 3))), "wrong probability columns")
        expect_value_error(lambda: dm._to_class_indices(np.zeros((2, 0))), "zero-column probabilities")
        expect_value_error(
            lambda: dm.compute_accuracy([0], np.array([[0.5, np.nan]]), num_classes=2),
            "NaN probabilities",
        )
        expect_value_error(lambda: dm.get_top_confusions([0], [0], top_n=0), "top_n 0")
        expect_value_error(lambda: dm.get_top_confusions([0], [0], top_n=1.5), "top_n float")

        y_all = np.arange(dm.NUM_CLASSES, dtype=np.int64)
        cm_all = dm.compute_confusion_matrix(y_all, y_all)
        assert cm_all.shape == (dm.NUM_CLASSES, dm.NUM_CLASSES)
        assert np.array_equal(cm_all, np.eye(dm.NUM_CLASSES, dtype=np.int64))
        report_all = dm.compute_classification_report(y_all, y_all)
        assert len(report_all["per_class"]) == dm.NUM_CLASSES
        assert [item["class_name"] for item in report_all["per_class"]] == dm.CLASS_NAMES
        assert np.isclose(report_all["macro_precision"], 1.0)
        assert np.isclose(report_all["macro_recall"], 1.0)
        assert np.isclose(report_all["macro_f1"], 1.0)
        assert np.isclose(report_all["weighted_f1"], 1.0)
        assert np.isclose(report_all["weighted_precision"], 1.0)
        assert np.isclose(report_all["weighted_recall"], 1.0)
        evaluation_all = dm.evaluate_predictions(y_all, y_all)
        assert evaluation_all["accuracy"] == 1.0
        assert evaluation_all["num_samples"] == dm.NUM_CLASSES
        assert evaluation_all["top_confusions"] == []
        print("PASS: evaluation validation and 24-class coverage")

        # 11. Data-loading schema and label-compatibility validation.
        csv_columns = ["label"] + [f"pixel{i + 1}" for i in range(dm.NUM_FEATURES)]

        duplicate_columns = temp_dir / "duplicate_columns.csv"
        duplicate_header = list(csv_columns)
        duplicate_header[-1] = duplicate_header[1]
        pd.DataFrame(
            np.zeros((2, len(duplicate_header)), dtype=np.int64), columns=duplicate_header
        ).to_csv(duplicate_columns, index=False)
        expect_value_error(lambda: dm.load_and_clean_csv(duplicate_columns), "duplicate column names")

        wrong_header = temp_dir / "wrong_header.csv"
        wrong_frame = pd.DataFrame(
            np.zeros((2, len(csv_columns)), dtype=np.int64), columns=csv_columns
        ).rename(columns={"label": "target"})
        wrong_frame.to_csv(wrong_header, index=False)
        expect_value_error(lambda: dm.load_and_clean_csv(wrong_header), "incorrect header")

        empty_csv = temp_dir / "empty_dataset.csv"
        pd.DataFrame(columns=csv_columns).to_csv(empty_csv, index=False)
        expect_value_error(lambda: dm.load_and_clean_csv(empty_csv), "empty CSV")

        all_invalid = temp_dir / "all_invalid.csv"
        pd.DataFrame(
            np.full((3, len(csv_columns)), -1, dtype=np.int64), columns=csv_columns
        ).to_csv(all_invalid, index=False)
        expect_value_error(lambda: dm.load_and_clean_csv(all_invalid), "CSV with no valid rows")

        compat_train = temp_dir / "compat_train.csv"
        compat_test = temp_dir / "compat_test.csv"
        pd.DataFrame(
            [[0] + [1] * dm.NUM_FEATURES, [1] + [2] * dm.NUM_FEATURES], columns=csv_columns
        ).to_csv(compat_train, index=False)
        pd.DataFrame([[2] + [3] * dm.NUM_FEATURES], columns=csv_columns).to_csv(compat_test, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(compat_train, compat_test),
            "test class absent from train",
        )
        pd.DataFrame([[0] + [4] * dm.NUM_FEATURES], columns=csv_columns).to_csv(compat_test, index=False)
        compat_X_train, compat_y_train, compat_X_test, compat_y_test = dm.load_and_clean_csv(
            compat_train, compat_test
        )
        assert compat_X_train.shape == (2, dm.NUM_FEATURES)
        assert compat_X_test.shape == (1, dm.NUM_FEATURES)
        assert compat_y_train.tolist() == [0, 1] and compat_y_test.tolist() == [0]
        print("PASS: data-loading schema and label compatibility")

        # 12. Automated real-dataset smoke test (skipped if data/ is absent).
        real_data = Path(__file__).resolve().parent / "data"
        real_train = real_data / "sign_mnist_train.csv"
        real_test = real_data / "sign_mnist_test.csv"
        if real_train.exists() and real_test.exists():
            real_results = {}
            for mode in ("standard", "minmax"):
                (
                    rX_train, ry_train, rX_val, ry_val,
                    rX_test, ry_test, rnames, rstats,
                ) = dm.load_and_prepare_data(real_data, 0.15, 42, mode)
                real_results[mode] = (
                    rX_train, ry_train, rX_val, ry_val, rX_test, ry_test, rnames, rstats
                )
                assert rX_train.shape == (23335, dm.NUM_FEATURES)
                assert rX_val.shape == (4120, dm.NUM_FEATURES)
                assert rX_test.shape == (7172, dm.NUM_FEATURES)
                assert ry_train.shape == (23335,) and ry_val.shape == (4120,) and ry_test.shape == (7172,)
                assert all(a.dtype == np.float32 for a in (rX_train, rX_val, rX_test))
                assert all(a.dtype == np.int64 for a in (ry_train, ry_val, ry_test))
                for labels in (ry_train, ry_val, ry_test):
                    assert set(np.unique(labels)) == set(range(dm.NUM_CLASSES))
                assert rnames == dm.CLASS_NAMES and len(rnames) == dm.NUM_CLASSES
                assert all(np.all(np.isfinite(a)) for a in (rX_train, rX_val, rX_test))
                if mode == "standard":
                    assert np.allclose(rX_train.mean(axis=0), 0.0, atol=1e-4)
                    assert np.allclose(rX_train.std(axis=0), 1.0, atol=1e-3)
                else:
                    assert rX_train.min() >= 0.0 and rX_train.max() <= 1.0
                minibatches = list(dm.create_mini_batches(rX_train, ry_train, 64, True, 42))
                mb_labels = np.concatenate([batch_y for _, batch_y in minibatches])
                assert len(minibatches) == 365
                assert len(minibatches[-1][1]) == len(ry_train) % 64 == 39
                assert np.array_equal(np.sort(mb_labels), np.sort(ry_train))
                assert len(np.unique(mb_labels)) == dm.NUM_CLASSES

            # Original test-set integrity and no data leakage.
            rX_train_raw, ry_train_all, rX_test_raw, ry_test_all = dm.load_and_clean_csv(
                real_train, real_test
            )
            raw_test_frame = pd.read_csv(real_test)
            raw_test_pixels = raw_test_frame.iloc[:, 1:].to_numpy(dtype=np.float32)
            raw_test_labels = raw_test_frame.iloc[:, 0].to_numpy(dtype=np.int64)
            assert raw_test_frame.shape == (7172, dm.NUM_FEATURES + 1)
            assert np.array_equal(rX_test_raw, raw_test_pixels)
            assert np.array_equal(ry_test_all, dm._remap_labels(raw_test_labels))
            split_train, _, _, _ = dm.stratified_train_val_split(rX_train_raw, ry_train_all, 0.15, 42)
            expected_std = dm.fit_stats(split_train, "standard")
            standard_stats = real_results["standard"][7]
            assert np.allclose(standard_stats["mean"], expected_std["mean"])
            assert np.allclose(standard_stats["std"], expected_std["std"])
            print("PASS: real dataset smoke test")
        else:
            print("SKIP: real dataset smoke test (data/ not found)")

        print("ALL TESTS PASSED.")
    finally:
        for path in temp_dir.iterdir():
            if path.is_file():
                path.unlink()
        if temp_dir.exists():
            temp_dir.rmdir()
