import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from poison_tester_ui.attacks.art_Poison_SVM_attack import (
    SVMClassifierParams,
    SVMPoisoningParams,
    run_svm_poisoning_attack,
)


class TestSVMPoisoningAttack(unittest.TestCase):
    def _make_binary_dataset(self):
        x, y = make_classification(
            n_samples=80,
            n_features=6,
            n_informative=6,
            n_redundant=0,
            n_classes=2,
            random_state=11,
        )
        x = x.astype(np.float32)
        mins = x.min(axis=0)
        maxs = x.max(axis=0)
        scale = np.where((maxs - mins) == 0.0, 1.0, (maxs - mins))
        x = (x - mins) / scale

        x_train, x_tmp, y_train, y_tmp = train_test_split(
            x,
            y,
            test_size=0.4,
            random_state=11,
            stratify=y,
        )
        x_val, x_test, y_val, y_test = train_test_split(
            x_tmp,
            y_tmp,
            test_size=0.5,
            random_state=11,
            stratify=y_tmp,
        )
        return x_train, y_train, x_val, y_val, x_test, y_test

    def test_run_svm_poisoning_attack_returns_augmented_dataset(self):
        x_train, y_train, x_val, y_val, x_test, y_test = self._make_binary_dataset()

        x_poisoned, y_poisoned, poisoned_indices, meta = run_svm_poisoning_attack(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            svm_params=SVMClassifierParams(kernel="linear", C=1.0),
            poison_params=SVMPoisoningParams(
                step=0.01,
                eps=0.5,
                max_iter=2,
                poison_count=1,
                verbose=False,
            ),
            seed=123,
        )

        self.assertEqual(x_poisoned.shape[0], x_train.shape[0] + 1)
        self.assertEqual(y_poisoned.shape[0], y_train.shape[0] + 1)
        self.assertEqual(poisoned_indices, [x_train.shape[0]])
        self.assertEqual(meta["poison_count"], 1)
        self.assertEqual(meta["original_train_size"], x_train.shape[0])
        self.assertEqual(meta["poisoned_train_size"], x_train.shape[0] + 1)
        self.assertIn("baseline_metrics", meta)
        self.assertIn("poisoned_metrics", meta)

    def test_run_svm_poisoning_attack_rejects_non_binary_labels(self):
        x, y = make_classification(
            n_samples=40,
            n_features=5,
            n_informative=5,
            n_redundant=0,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=19,
        )
        x = x.astype(np.float32)
        x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.25, random_state=19, stratify=y)

        with self.assertRaises(ValueError):
            run_svm_poisoning_attack(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                svm_params=SVMClassifierParams(kernel="linear"),
                poison_params=SVMPoisoningParams(poison_count=1, max_iter=1, verbose=False),
            )


if __name__ == "__main__":
    unittest.main()