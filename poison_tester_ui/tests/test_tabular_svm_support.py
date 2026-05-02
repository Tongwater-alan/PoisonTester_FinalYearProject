import os
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.svm import SVC

from poison_tester_ui.data.tabular_loader import load_tabular_splits
from poison_tester_ui.models.sklearn_svm_loader import load_sklearn_svc_model, train_sklearn_svc_classifier
from poison_tester_ui.attacks.art_Poison_SVM_attack import SVMClassifierParams


class TestTabularSVMSupport(unittest.TestCase):
    def _make_binary_data(self):
        x, y = make_classification(
            n_samples=90,
            n_features=5,
            n_informative=5,
            n_redundant=0,
            n_classes=2,
            random_state=17,
        )
        x = x.astype(np.float32)
        mins = x.min(axis=0)
        maxs = x.max(axis=0)
        scale = np.where((maxs - mins) == 0.0, 1.0, (maxs - mins))
        x = (x - mins) / scale
        return x, y.astype(np.int64)

    def test_load_tabular_splits_from_npz(self):
        x, y = self._make_binary_data()
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = os.path.join(tmpdir, "toy_tabular.npz")
            np.savez(
                npz_path,
                x_train=x[:50],
                y_train=y[:50],
                x_val=x[50:70],
                y_val=y[50:70],
                x_test=x[70:],
                y_test=y[70:],
            )
            splits = load_tabular_splits(npz_path)

        self.assertEqual(splits.num_features, 5)
        self.assertEqual(splits.num_classes, 2)
        self.assertEqual(splits.x_train.shape[1], 5)
        self.assertTrue(set(splits.y_train.tolist()).issubset({0, 1}))

    def test_load_tabular_splits_from_csv(self):
        x, y = self._make_binary_data()
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "toy_tabular.csv")
            df = pd.DataFrame(x, columns=[f"f_{i}" for i in range(x.shape[1])])
            df["label"] = y
            df.to_csv(csv_path, index=False)
            splits = load_tabular_splits(csv_path, label_column="label", val_ratio=0.1, test_ratio=0.2, seed=123)

        self.assertEqual(splits.num_features, 5)
        self.assertEqual(splits.num_classes, 2)
        self.assertGreater(splits.x_test.shape[0], 0)

    def test_train_and_load_sklearn_svc_classifier(self):
        x, y = self._make_binary_data()
        x_train, y_train = x[:60], y[:60]

        classifier, info, params = train_sklearn_svc_classifier(
            x_train=x_train,
            y_train=y_train,
            svm_params=SVMClassifierParams(kernel="linear", C=1.0, random_state=123),
        )
        self.assertEqual(info.num_classes, 2)
        self.assertEqual(params.kernel, "linear")
        pred = classifier.predict(x_train[:4])
        self.assertEqual(pred.shape, (4, 2))

        raw_model = SVC(kernel="rbf", C=0.5, gamma="scale", random_state=123)
        raw_model.fit(x_train, y_train)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "svc.joblib")
            joblib.dump(raw_model, model_path)
            loaded_classifier, loaded_info, loaded_params = load_sklearn_svc_model(
                model_path=model_path,
                x_refit=x_train,
                y_refit=y_train,
            )

        self.assertEqual(loaded_info.source_type, "loaded_model_refit")
        self.assertEqual(loaded_params.kernel, "rbf")
        loaded_pred = loaded_classifier.predict(x_train[:3])
        self.assertEqual(loaded_pred.shape, (3, 2))


if __name__ == "__main__":
    unittest.main()