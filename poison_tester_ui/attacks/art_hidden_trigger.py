from __future__ import annotations
import types
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional

import numpy as np

from art.attacks.poisoning.hidden_trigger_backdoor.hidden_trigger_backdoor import HiddenTriggerBackdoor

from poison_tester_ui.attacks.simple_image_mask_backdoor import SimpleImageMaskBackdoor


# ---------------------------------------------------------------------------
# Monkey-patch: fix stale poison_samples_preprocessed in ART Keras backend.
# ART's HiddenTriggerBackdoorKeras.poison() computes
# poison_samples_preprocessed *once* before the inner optimisation loop but
# never refreshes it after gradient updates to poison_samples, so the
# submodel always sees the original features and loss never changes.
# This patched version moves the preprocessing call inside the loop.
# ---------------------------------------------------------------------------
def _patched_keras_poison(self, x, y=None, **kwargs):
    import tensorflow as tf
    from scipy.spatial import distance
    from art.attacks.poisoning.hidden_trigger_backdoor.loss_meter import LossMeter
    from art.utils import check_and_transform_label_format
    from tqdm.auto import trange

    data = np.copy(x)
    if y is None:
        estimated_labels = self.estimator.predict(data)
    else:
        estimated_labels = check_and_transform_label_format(
            y, nb_classes=self.estimator.nb_classes
        )

    # --- target indices ---
    poison_class = self.target
    poison_indices = np.where(
        np.all(estimated_labels == poison_class, axis=1)
    )[0]
    num_poison = int(np.ceil(self.poison_percent * len(poison_indices)))
    if num_poison == 0:
        raise ValueError("No data points with target label found")
    poison_indices = np.random.choice(poison_indices, num_poison, replace=False)

    # --- source indices ---
    trigger_class = self.source
    trigger_indices = np.where(
        np.all(estimated_labels == trigger_class, axis=1)
    )[0]
    num_trigger = min(len(trigger_indices), num_poison)
    if num_trigger == 0:
        raise ValueError("No data points with source label found")
    if num_trigger < num_poison:
        raise ValueError("Fewer source images than poison images")
    trigger_indices = np.random.choice(trigger_indices, num_poison, replace=False)

    batches = int(np.ceil(num_poison / float(self.batch_size)))
    losses = LossMeter()
    final_poison = np.copy(data[poison_indices])
    original_images = np.copy(data[poison_indices])

    layer_output = self._get_keras_tensor()
    submodel = tf.keras.Model(
        inputs=self.estimator._model.inputs, outputs=layer_output
    )

    for batch_id in trange(batches, desc="Hidden Trigger", disable=not self.verbose):
        cur_index = self.batch_size * batch_id
        offset = min(self.batch_size, num_poison - cur_index)
        poison_batch_indices = poison_indices[cur_index : cur_index + offset]
        trigger_batch_indices = trigger_indices[cur_index : cur_index + offset]

        poison_samples = data[poison_batch_indices]
        trigger_samples, _ = self.backdoor.poison(
            data[trigger_batch_indices], self.target, broadcast=True
        )

        trigger_samples_preprocessed = self._apply_preprocessing(trigger_samples)
        feat1 = submodel(trigger_samples_preprocessed, training=False).numpy()
        feat1 = feat1.reshape(feat1.shape[0], -1)

        for i in range(self.max_iter):
            decay_exp = (
                (i // self.decay_iter)
                if isinstance(self.decay_iter, int)
                else sum(1 for d in self.decay_iter if d <= i)
            )
            learning_rate = self.learning_rate * (self.decay_coeff ** decay_exp)

            # ✅ FIX: recompute preprocessed input every iteration
            poison_samples_preprocessed = self._apply_preprocessing(poison_samples)

            feat2 = submodel(poison_samples_preprocessed, training=False).numpy()
            feat2 = feat2.reshape(feat2.shape[0], -1)
            feat1_match = feat1.copy()
            dist = distance.cdist(feat1, feat2, "minkowski")
            for _ in range(len(feat2)):
                min_index = np.squeeze((dist == np.min(dist)).nonzero())
                feat1[min_index[1]] = feat1_match[min_index[0]]
                dist[min_index[0], min_index[1]] = 1e5

            loss = np.linalg.norm(feat1 - feat2) ** 2
            losses.update(float(loss), len(trigger_samples))

            with tf.GradientTape() as tape:
                poison_tensor = tf.convert_to_tensor(
                    poison_samples_preprocessed, dtype=tf.float32
                )
                tape.watch(poison_tensor)
                feat2_tensor = submodel(poison_tensor, training=False)
                feat2_flat = tf.reshape(feat2_tensor, (tf.shape(feat2_tensor)[0], -1))
                loss_tf = tf.reduce_sum(
                    tf.square(
                        tf.convert_to_tensor(feat1, dtype=tf.float32) - feat2_flat
                    )
                )

            attack_grad = tape.gradient(loss_tf, poison_tensor).numpy()
            poison_samples -= learning_rate * attack_grad
            pert = poison_samples - original_images[cur_index : cur_index + offset]
            pert = np.clip(pert, -self.eps, self.eps)
            poison_samples = pert + original_images[cur_index : cur_index + offset]
            if self.estimator.clip_values is not None:
                min_val, max_val = self.estimator.clip_values
                poison_samples = np.clip(poison_samples, min_val, max_val)

            if i % self.print_iter == 0:
                print(
                    f"Batch: {batch_id} | i: {i:5d} | "
                    f"LR: {learning_rate:2.5f} | "
                    f"Loss Val: {losses.val:5.3f} | Loss Avg: {losses.avg:5.3f}"
                )

            if loss < self.stopping_threshold or i == (self.max_iter - 1):
                print(f"Max_Loss: {loss}")
                final_poison[cur_index : cur_index + offset] = poison_samples
                break

    return final_poison, poison_indices


@dataclass
class HiddenTriggerParams:
    # ART params
    eps: float = 0.1
    learning_rate: float = 0.001
    decay_coeff: float = 0.1
    decay_iter: int = 2000
    stopping_threshold: float = 10.0
    max_iter: int = 3000
    batch_size: int = 32
    poison_percent: float = 0.1
    verbose: bool = True
    print_iter: int = 100

    # backdoor params (image/mask)
    location: str = "bottom-right"
    alpha: float = 1.0
    scale: float = 1.0


def one_hot(label: int, nb_classes: int) -> np.ndarray:
    y = np.zeros((1, nb_classes), dtype=np.float32)
    y[0, int(label)] = 1.0
    return y


def run_hidden_trigger_backdoor_art(
    *,
    classifier,  # ART classifier (KerasClassifier)
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,  # (N,)
    target_label: int,
    source_label: int,
    feature_layer: str,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: HiddenTriggerParams,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    """
    Returns:
    - x_train_poisoned (NHWC float32)
    - y_train_poisoned_int (N,)
    - poisoned_indices
    - meta
    """
    rng = np.random.RandomState(seed)  # noqa: F841 – not used but kept for seed-trace
    np.random.seed(seed)

    nb_classes = classifier.nb_classes

    # target/source as arrays (per ART HiddenTriggerBackdoor._check_params)
    target = one_hot(target_label, nb_classes)
    source = one_hot(source_label, nb_classes)

    backdoor = SimpleImageMaskBackdoor(
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        location=params.location,
        alpha=params.alpha,
        scale=getattr(params, "scale", 1.0),
    )

    attack = HiddenTriggerBackdoor(
        classifier=classifier,
        target=target,
        source=source,
        feature_layer=feature_layer,
        backdoor=backdoor,  # type: ignore[arg-type]
        eps=params.eps,
        learning_rate=params.learning_rate,
        decay_coeff=params.decay_coeff,
        decay_iter=params.decay_iter,
        stopping_threshold=params.stopping_threshold,
        max_iter=params.max_iter,
        batch_size=params.batch_size,
        poison_percent=params.poison_percent,
        is_index=False,
        verbose=params.verbose,
        print_iter=params.print_iter,
    )

    # Need y in one-hot for KerasClassifier predict/label handling; we have ints, convert:
    y_onehot = np.eye(nb_classes, dtype=np.float32)[y_train_int]

    # Monkey-patch the Keras backend to fix stale preprocessing (see module docstring)
    attack._attack.poison = types.MethodType(_patched_keras_poison, attack._attack)

    poisoned_x, poisoned_indices = attack.poison(x_train_nhwc, y_onehot)
    poisoned_indices = list(map(int, poisoned_indices))

    x_out = np.copy(x_train_nhwc)
    x_out[poisoned_indices] = poisoned_x

    # Notebook-faithful hidden trigger is clean-label: poisoned samples stay in the
    # target-class pool, but their training labels are not rewritten here.
    y_out = np.copy(y_train_int)

    meta = {
        "poisoned_count": len(poisoned_indices),
        "poisoned_fraction": float(len(poisoned_indices) / max(1, x_train_nhwc.shape[0])),
        "target_label": int(target_label),
        "source_label": int(source_label),
        "label_mode": "clean-label",
        "feature_layer": feature_layer,
        "params": params.__dict__,
    }
    return x_out, y_out, poisoned_indices, meta