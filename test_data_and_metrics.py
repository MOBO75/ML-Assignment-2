"""Self-tests for data_and_metrics.py using temporary synthetic data."""

from pathlib import Path

import numpy as np
import pandas as pd

import data_and_metrics as dm


if __name__ == "__main__":
    print("Running data_and_metrics tests...")

    def expect_value_error(call, label):
        try:
            call()
        except ValueError:
            return
        raise AssertionError(f"{label} must raise ValueError.")

    def expect_file_not_found(call, label):
        try:
            call()
        except FileNotFoundError:
            return
        raise AssertionError(f"{label} must raise FileNotFoundError.")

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
        X_train_raw, y_train, X_test_raw, y_test = dm.load_and_clean_csv(
            train_csv, test_csv
        )
        assert X_train_raw.shape == (479, dm.NUM_FEATURES)
        assert X_test_raw.shape == (121, dm.NUM_FEATURES)
        assert y_train.shape == (479,) and y_test.shape == (121,)
        assert X_train_raw.dtype == np.float32 and y_train.dtype == np.int64
        assert X_test_raw.dtype == np.float32 and y_test.dtype == np.int64
        assert np.all(np.isfinite(X_train_raw)) and np.all(np.isfinite(X_test_raw))
        assert X_train_raw.min() >= 0 and X_train_raw.max() <= 255
        assert X_test_raw.min() >= 0 and X_test_raw.max() <= 255
        assert set(np.unique(y_train)) == set(range(dm.NUM_CLASSES))
        assert set(np.unique(y_test)) == set(range(dm.NUM_CLASSES))
        assert y_train.min() == 0 and y_train.max() == dm.NUM_CLASSES - 1
        train_keys = [row.tobytes() for row in X_train_raw]
        test_keys = [row.tobytes() for row in X_test_raw]
        conflict_key = np.array(conflict_pixels, dtype=np.float32).tobytes()
        assert len(set(train_keys)) == len(train_keys)
        assert conflict_key not in set(train_keys)
        assert len(set(train_keys).intersection(test_keys)) == 0
        overlap_key = X_test_raw[-1].tobytes()
        assert overlap_key in set(test_keys) and overlap_key not in set(train_keys)
        raw_test_pixels = np.array([row[1:] for row in test_rows], dtype=np.float32)
        assert np.array_equal(X_test_raw, raw_test_pixels)
        print("PASS: loading, cleaning, duplicates, overlap, mapping, test integrity")

        # 2. Schema, missing-file, invalid-data, and label-compatibility checks.
        bad_csv = temp_dir / "bad_schema.csv"
        pd.DataFrame(np.zeros((2, 10))).to_csv(bad_csv, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(bad_csv, test_csv), "bad schema"
        )
        expect_file_not_found(
            lambda: dm.load_and_clean_csv(temp_dir / "missing.csv", test_csv),
            "missing train CSV",
        )
        expect_file_not_found(
            lambda: dm.load_and_clean_csv(train_csv, temp_dir / "missing.csv"),
            "missing test CSV",
        )
        expect_file_not_found(
            lambda: dm.load_and_prepare_data(temp_dir / "missing_dir"),
            "missing dataset directory",
        )

        wrong_header = temp_dir / "wrong_header.csv"
        pd.DataFrame(
            np.zeros((2, dm.NUM_FEATURES + 1), dtype=np.int64),
            columns=["target"] + [f"pixel{i + 1}" for i in range(dm.NUM_FEATURES)],
        ).to_csv(wrong_header, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(wrong_header, test_csv), "incorrect header"
        )

        empty_csv = temp_dir / "empty.csv"
        pd.DataFrame(columns=columns).to_csv(empty_csv, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(empty_csv, test_csv), "empty CSV"
        )

        all_invalid = temp_dir / "all_invalid.csv"
        pd.DataFrame(
            np.full((3, dm.NUM_FEATURES + 1), -1, dtype=np.int64), columns=columns
        ).to_csv(all_invalid, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(all_invalid, test_csv),
            "CSV with no valid rows",
        )

        compat_train = temp_dir / "compat_train.csv"
        compat_test = temp_dir / "compat_test.csv"
        pd.DataFrame(
            [[0] + [1] * dm.NUM_FEATURES, [1] + [2] * dm.NUM_FEATURES],
            columns=columns,
        ).to_csv(compat_train, index=False)
        pd.DataFrame(
            [[2] + [3] * dm.NUM_FEATURES], columns=columns
        ).to_csv(compat_test, index=False)
        expect_value_error(
            lambda: dm.load_and_clean_csv(compat_train, compat_test),
            "test class absent from train",
        )
        pd.DataFrame(
            [[0] + [4] * dm.NUM_FEATURES], columns=columns
        ).to_csv(compat_test, index=False)
        c_X_train, c_y_train, c_X_test, c_y_test = dm.load_and_clean_csv(
            compat_train, compat_test
        )
        assert c_X_train.shape == (2, dm.NUM_FEATURES)
        assert c_X_test.shape == (1, dm.NUM_FEATURES)
        assert c_y_train.tolist() == [0, 1] and c_y_test.tolist() == [0]
        print("PASS: schema, missing files, invalid data, label compatibility")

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
        assert np.array_equal(sy_train, sy_train2)
        assert np.array_equal(sy_val, sy_val2)
        assert np.array_equal(sX_val[:, 0], sX_val2[:, 0])
        for label in range(dm.NUM_CLASSES):
            assert np.sum(sy_val == label) == 3
            assert np.sum(sy_train == label) == 17
        train_ids = set(sX_train[:, 0].astype(int).tolist())
        val_ids = set(sX_val[:, 0].astype(int).tolist())
        assert not train_ids.intersection(val_ids)
        assert len(train_ids) + len(val_ids) == 480
        print("PASS: stratified train/validation split")

        # 4. Standard preprocessing, consistency, and validation.
        data = rng.integers(0, 256, size=(50, dm.NUM_FEATURES)).astype(np.float32)
        data[:, 0] = 5.0  # Constant column tests epsilon handling.
        stats = dm.fit_stats(data)
        assert set(stats.keys()) == {"mean", "std"}
        batch = dm.preprocess_batch(data, stats)
        assert batch.shape == data.shape and batch.dtype == np.float32
        assert np.all(np.isfinite(batch))
        assert np.allclose(batch[:, 1:].mean(axis=0), 0.0, atol=1e-4)
        assert np.allclose(batch[:, 1:].std(axis=0), 1.0, atol=1e-3)
        assert np.allclose(batch[:, 0], 0.0)
        assert dm.preprocess_single(data[0], stats).dtype == np.float32
        assert np.allclose(
            dm.preprocess_single(data[0], stats), batch[0], atol=1e-6
        )
        sample_gray = data[0].reshape(dm.IMG_SHAPE)
        assert np.allclose(
            dm.preprocess_single(sample_gray, stats), batch[0], atol=1e-6
        )

        expect_value_error(
            lambda: dm.preprocess_batch(
                np.zeros((0, dm.NUM_FEATURES), dtype=np.float32), stats
            ),
            "empty batch (0, 784)",
        )
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((0, 2), dtype=np.float32), stats),
            "empty batch (0, 2)",
        )
        expect_value_error(
            lambda: dm.preprocess_batch(np.zeros((2,), dtype=np.float32), stats),
            "1D batch",
        )
        for bad_shape in ((783,), (27, 28), (28, 28, 3)):
            expect_value_error(
                lambda s=bad_shape: dm.preprocess_single(
                    np.zeros(s, dtype=np.float32), stats
                ),
                f"image shape {bad_shape}",
            )
        for bad_value in (-1.0, 300.0):
            for shape in ((dm.NUM_FEATURES,), dm.IMG_SHAPE):
                expect_value_error(
                    lambda s=shape, v=bad_value: dm.preprocess_single(
                        np.full(s, v, dtype=np.float32), stats
                    ),
                    f"pixel {bad_value} for shape {shape}",
                )
        for bad_value in (np.nan, np.inf):
            for shape in ((dm.NUM_FEATURES,), dm.IMG_SHAPE):
                expect_value_error(
                    lambda s=shape, v=bad_value: dm.preprocess_single(
                        np.full(s, v, dtype=np.float32), stats
                    ),
                    f"non-finite value for shape {shape}",
                )
        print("PASS: standard preprocessing, single/batch consistency, validation")

        # 5. Mini-batches.
        mb_X = np.zeros((103, 4), dtype=np.float32)
        mb_X[:, 0] = np.arange(103)
        mb_y = np.arange(103, dtype=np.int64)
        ordered = list(dm.create_mini_batches(mb_X, mb_y, batch_size=32, shuffle=False))
        assert [len(b[1]) for b in ordered] == [32, 32, 32, 7]
        assert np.array_equal(
            np.concatenate([b[1] for b in ordered]), np.arange(103)
        )
        shuffled = list(dm.create_mini_batches(mb_X, mb_y, 32, True, 99))
        assert [len(b[1]) for b in shuffled] == [32, 32, 32, 7]
        shuffled_y = np.concatenate([b[1] for b in shuffled])
        assert np.array_equal(np.sort(shuffled_y), np.arange(103))
        assert len(set(shuffled_y.tolist())) == 103
        for batch_X, batch_y in shuffled:
            assert np.array_equal(batch_X[:, 0].astype(int), batch_y)
        shuffled2 = list(dm.create_mini_batches(mb_X, mb_y, 32, True, 99))
        assert all(
            np.array_equal(a[1], b[1]) for a, b in zip(shuffled, shuffled2)
        )
        expect_value_error(
            lambda: list(
                dm.create_mini_batches(
                    np.zeros((10,), dtype=np.float32), np.arange(10), 4
                )
            ),
            "1D X",
        )
        expect_value_error(
            lambda: list(
                dm.create_mini_batches(
                    np.zeros((10, 4), dtype=np.float32),
                    np.zeros((10, 1), dtype=np.int64),
                    4,
                )
            ),
            "2D y",
        )
        expect_value_error(
            lambda: list(dm.create_mini_batches(mb_X, mb_y[:-1], 4)),
            "mismatched lengths",
        )
        expect_value_error(
            lambda: list(
                dm.create_mini_batches(
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    4,
                )
            ),
            "empty input",
        )
        for bad_size in (0, -1, 2.5):
            expect_value_error(
                lambda s=bad_size: list(dm.create_mini_batches(mb_X, mb_y, s)),
                f"batch_size {bad_size!r}",
            )
        generator = dm.create_mini_batches(mb_X, mb_y, 4)
        assert hasattr(generator, "__iter__") and hasattr(generator, "__next__")
        print("PASS: mini-batch completeness, shuffling, alignment, validation")

        # 6. Evaluation metrics (24 classes, 0..23).
        y_true = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
        y_pred = np.array([0, 1, 1, 1, 2, 0, 2], dtype=np.int64)
        assert np.array_equal(dm._to_class_indices(y_pred), y_pred)
        assert np.isclose(dm.compute_accuracy(y_true, y_pred), 5.0 / 7.0)
        probs = np.zeros((7, dm.NUM_CLASSES), dtype=np.float32)
        probs[np.arange(7), y_pred] = 1.0
        assert np.isclose(dm.compute_accuracy(y_true, probs), 5.0 / 7.0)
        cm = dm.compute_confusion_matrix(y_true, y_pred)
        assert cm.shape == (dm.NUM_CLASSES, dm.NUM_CLASSES)
        assert cm.dtype == np.int64
        expected_cm = np.zeros((dm.NUM_CLASSES, dm.NUM_CLASSES), dtype=np.int64)
        expected_cm[:3, :3] = [[1, 1, 0], [0, 2, 0], [1, 0, 2]]
        assert np.array_equal(cm, expected_cm)
        evaluation = dm.evaluate_predictions(y_true, probs)
        assert sorted(evaluation.keys()) == [
            "accuracy", "confusion_matrix", "num_samples", "top_confusions"
        ]
        assert evaluation["num_samples"] == 7
        assert np.isclose(evaluation["accuracy"], 5.0 / 7.0)
        assert np.array_equal(evaluation["confusion_matrix"], expected_cm)
        top = evaluation["top_confusions"]
        assert len(top) == 2
        assert top[0]["true_index"] == 0 and top[0]["predicted_index"] == 1
        assert top[0]["count"] == 1
        assert top[1]["true_index"] == 2 and top[1]["predicted_index"] == 0
        assert top[1]["count"] == 1

        y_all = np.arange(dm.NUM_CLASSES, dtype=np.int64)
        evaluation_all = dm.evaluate_predictions(y_all, y_all)
        assert evaluation_all["accuracy"] == 1.0
        assert evaluation_all["num_samples"] == dm.NUM_CLASSES
        assert np.array_equal(
            evaluation_all["confusion_matrix"],
            np.eye(dm.NUM_CLASSES, dtype=np.int64),
        )
        assert evaluation_all["top_confusions"] == []

        many_true = np.arange(6, dtype=np.int64)
        many_pred = np.array([1, 2, 3, 4, 5, 0], dtype=np.int64)
        many_eval = dm.evaluate_predictions(many_true, many_pred)
        assert len(many_eval["top_confusions"]) == 5
        assert all(item["count"] == 1 for item in many_eval["top_confusions"])
        print("PASS: accuracy, confusion matrix, top 5 confusions")

        # 7. Evaluation input validation.
        empty = np.array([], dtype=np.int64)
        for metric in (
            dm.compute_accuracy,
            dm.compute_confusion_matrix,
            dm.evaluate_predictions,
        ):
            expect_value_error(
                lambda m=metric: m(empty, empty), f"{metric.__name__} empty"
            )
            expect_value_error(
                lambda m=metric: m(np.array([0, 1]), np.array([0])),
                f"{metric.__name__} mismatched",
            )
        expect_value_error(
            lambda: dm.compute_accuracy([-1], [0]), "negative label"
        )
        expect_value_error(
            lambda: dm.compute_accuracy([24], [0]), "out-of-range label"
        )
        expect_value_error(
            lambda: dm.compute_confusion_matrix([0], [24]),
            "out-of-range prediction",
        )
        expect_value_error(
            lambda: dm.compute_accuracy([np.nan], [0]), "NaN label"
        )
        expect_value_error(
            lambda: dm.compute_accuracy([0], [np.inf]), "Inf prediction"
        )
        expect_value_error(
            lambda: dm.compute_accuracy([0], np.zeros((1, 3))),
            "wrong probability columns",
        )
        expect_value_error(
            lambda: dm.compute_accuracy([0], np.zeros((1, 23))),
            "23 probability columns",
        )
        expect_value_error(
            lambda: dm.compute_accuracy(
                [0], np.array([[0.5, np.nan] + [0.0] * 22])
            ),
            "NaN probabilities",
        )
        expect_value_error(
            lambda: dm.compute_confusion_matrix([0], np.zeros((1, 12))),
            "confusion wrong probability columns",
        )
        expect_value_error(
            lambda: dm.evaluate_predictions([0], np.zeros((1, 25))),
            "evaluation wrong probability columns",
        )
        expect_value_error(
            lambda: dm.compute_accuracy(np.zeros((1, 2, 2)), [0]),
            "unsupported shape",
        )
        print("PASS: evaluation input validation")

        # 8. Full pipeline.
        X_train, y_tr, X_val, y_val, X_test, y_te, names, stats = (
            dm.load_and_prepare_data(temp_dir, val_ratio=0.15, seed=42)
        )
        assert names == dm.CLASS_NAMES and len(names) == dm.NUM_CLASSES
        assert X_train.shape == (407, dm.NUM_FEATURES)
        assert X_val.shape == (72, dm.NUM_FEATURES)
        assert X_test.shape == (121, dm.NUM_FEATURES)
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
        expected_stats = dm.fit_stats(raw_split_train)
        assert set(stats.keys()) == {"mean", "std"}
        assert np.allclose(stats["mean"], expected_stats["mean"])
        assert np.allclose(stats["std"], expected_stats["std"])
        assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-4)
        assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-3)
        print("PASS: full load_and_prepare_data pipeline (standard)")

        # 9. Automated real-dataset smoke test (skipped when data/ is absent).
        real_data = Path(__file__).resolve().parent / "data"
        real_train = real_data / "sign_mnist_train.csv"
        real_test = real_data / "sign_mnist_test.csv"
        if real_train.exists() and real_test.exists():
            (
                rX_train, ry_train, rX_val, ry_val,
                rX_test, ry_test, rnames, rstats,
            ) = dm.load_and_prepare_data(real_data, 0.15, 42)
            assert rX_train.shape == (23335, dm.NUM_FEATURES)
            assert rX_val.shape == (4120, dm.NUM_FEATURES)
            assert rX_test.shape == (7172, dm.NUM_FEATURES)
            assert ry_train.shape == (23335,)
            assert ry_val.shape == (4120,)
            assert ry_test.shape == (7172,)
            assert all(a.dtype == np.float32 for a in (rX_train, rX_val, rX_test))
            assert all(a.dtype == np.int64 for a in (ry_train, ry_val, ry_test))
            for labels in (ry_train, ry_val, ry_test):
                assert set(np.unique(labels)) == set(range(dm.NUM_CLASSES))
            assert rnames == dm.CLASS_NAMES and len(rnames) == dm.NUM_CLASSES
            assert all(np.all(np.isfinite(a)) for a in (rX_train, rX_val, rX_test))
            assert np.allclose(rX_train.mean(axis=0), 0.0, atol=1e-4)
            assert np.allclose(rX_train.std(axis=0), 1.0, atol=1e-3)

            minibatches = list(
                dm.create_mini_batches(rX_train, ry_train, 64, True, 42)
            )
            mb_labels = np.concatenate([batch_y for _, batch_y in minibatches])
            assert len(minibatches) == 365
            assert len(minibatches[-1][1]) == len(ry_train) % 64 == 39
            assert np.array_equal(np.sort(mb_labels), np.sort(ry_train))
            assert len(np.unique(mb_labels)) == dm.NUM_CLASSES

            rX_train_raw, ry_train_all, rX_test_raw, ry_test_all = (
                dm.load_and_clean_csv(real_train, real_test)
            )
            raw_test_frame = pd.read_csv(real_test)
            raw_test_pixels = raw_test_frame.iloc[:, 1:].to_numpy(dtype=np.float32)
            raw_test_labels = raw_test_frame.iloc[:, 0].to_numpy(dtype=np.int64)
            assert raw_test_frame.shape == (7172, dm.NUM_FEATURES + 1)
            assert np.array_equal(rX_test_raw, raw_test_pixels)
            assert np.array_equal(
                ry_test_all, dm._remap_labels(raw_test_labels)
            )
            split_train, _, _, _ = dm.stratified_train_val_split(
                rX_train_raw, ry_train_all, 0.15, 42
            )
            expected_std = dm.fit_stats(split_train)
            assert np.allclose(rstats["mean"], expected_std["mean"])
            assert np.allclose(rstats["std"], expected_std["std"])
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
