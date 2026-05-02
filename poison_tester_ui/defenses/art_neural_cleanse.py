from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from art.estimators.poison_mitigation.neural_cleanse.keras import KerasNeuralCleanse


logger = logging.getLogger(__name__)


NEURAL_CLEANSE_MITIGATION_PASSES = 10


@dataclass
class NeuralCleanseParams:
    # KerasNeuralCleanse constructor parameters
    use_logits: bool = False
    channels_first: bool = False
    clip_values: Tuple[float, float] | None = None
    preprocessing: Any = (0.0, 1.0)
    input_layer: int = 0
    output_layer: int = 0
    steps: int = 1000
    init_cost: float = 0.001
    norm: int | float = 1
    learning_rate: float = 0.1
    attack_success_threshold: float = 0.99
    patience: int = 5
    early_stop: bool = True
    early_stop_threshold: float = 0.99
    early_stop_patience: int = 10
    cost_multiplier: float = 1.5
    batch_size: int = 64

    # Mitigation controls
    mitigation_types: List[str] = field(default_factory=lambda: ["unlearning", "pruning", "filtering"])


class ProgressLoggingKerasNeuralCleanse(KerasNeuralCleanse):
    def __init__(
        self,
        *args,
        log_callback: Callable[[str], None] | None = None,
        progress_log_interval_pct: int = 5,
        **kwargs,
    ) -> None:
        self._log_callback = log_callback
        self._progress_log_interval_pct = max(1, min(100, int(progress_log_interval_pct)))
        super().__init__(*args, **kwargs)
        self._last_train_diagnostics: Dict[str, float] = {}
        self._last_reverse_engineering_results: List[Dict[str, Any]] = []
        self._install_diagnostic_train_step()

    def _emit_progress_log(self, message: str) -> None:
        if self._log_callback is None:
            return
        try:
            self._log_callback(str(message))
        except Exception:
            return

    @staticmethod
    def _progress_bar(percent: int, width: int = 20) -> str:
        clamped = max(0, min(100, int(percent)))
        filled = int(round((clamped / 100.0) * width))
        filled = max(0, min(width, filled))
        return "#" * filled + "-" * (width - filled)

    @staticmethod
    def _combined_rms(*values: Any) -> float:
        import tensorflow as tf

        sum_sq = tf.constant(0.0, dtype=tf.float32)
        elem_count = tf.constant(0.0, dtype=tf.float32)
        for value in values:
            if value is None:
                continue
            tensor = tf.cast(value, tf.float32)
            sum_sq += tf.reduce_sum(tf.square(tensor))
            elem_count += tf.cast(tf.size(tensor), tf.float32)

        if float(elem_count.numpy()) <= 0.0:
            return 0.0
        return float(tf.sqrt(sum_sq / elem_count).numpy())

    def _create_optimizer(self):
        from keras.optimizers import Adam

        return Adam(learning_rate=float(self.learning_rate), beta_1=0.5, beta_2=0.9)

    def reset(self) -> None:
        # Recreate the NC optimizer instead of mutating its tracked variables.
        # This avoids wiping Keras-managed state like the learning rate variable.
        self.cost = self.init_cost
        self.cost_tensor.assign(self.init_cost)
        self.opt = self._create_optimizer()
        self._last_train_diagnostics = {}

    def _install_diagnostic_train_step(self) -> None:
        import tensorflow as tf

        # Track raw-space and projected-space movement separately so zero-gradient
        # failures can be distinguished from updates that do not change the mask/pattern effectively.
        def train_step(x_batch, y_batch):
            mask_raw_before = tf.identity(self.mask_tensor_raw)
            pattern_raw_before = tf.identity(self.pattern_tensor_raw)

            with tf.GradientTape() as tape:
                self.mask_tensor = tf.tanh(self.mask_tensor_raw) / (2 - self.epsilon) + 0.5
                self.pattern_tensor = tf.tanh(self.pattern_tensor_raw) / (2 - self.epsilon) + 0.5

                reverse_mask_tensor = 1.0 - self.mask_tensor
                x_adv = reverse_mask_tensor * x_batch + self.mask_tensor * self.pattern_tensor

                y_pred = self.model(x_adv, training=False)
                loss_ce = tf.keras.losses.categorical_crossentropy(y_batch, y_pred, from_logits=self.use_logits)

                correct = tf.equal(tf.argmax(y_pred, axis=1), tf.argmax(y_batch, axis=1))
                loss_acc = tf.reduce_mean(tf.cast(correct, tf.float32))

                if self.norm == 1:
                    loss_reg = tf.reduce_sum(tf.abs(self.mask_tensor)) / tf.cast(tf.shape(self.mask_tensor)[-1], tf.float32)
                elif self.norm == 2:
                    loss_reg = tf.sqrt(
                        tf.reduce_sum(tf.square(self.mask_tensor)) / tf.cast(tf.shape(self.mask_tensor)[-1], tf.float32)
                    )
                else:
                    raise ValueError(f"Unsupported norm {self.norm}")

                loss_combined = tf.reduce_mean(loss_ce) + self.cost * loss_reg

            grads = tape.gradient(loss_combined, [self.mask_tensor_raw, self.pattern_tensor_raw])
            grad_rms = self._combined_rms(*grads)

            self.opt.apply_gradients(zip(grads, [self.mask_tensor_raw, self.pattern_tensor_raw]))

            mask_before = tf.tanh(mask_raw_before) / (2 - self.epsilon) + 0.5
            pattern_before = tf.tanh(pattern_raw_before) / (2 - self.epsilon) + 0.5
            mask_raw_after = tf.identity(self.mask_tensor_raw)
            pattern_raw_after = tf.identity(self.pattern_tensor_raw)
            mask_after = tf.tanh(mask_raw_after) / (2 - self.epsilon) + 0.5
            pattern_after = tf.tanh(pattern_raw_after) / (2 - self.epsilon) + 0.5

            raw_step_rms = self._combined_rms(mask_raw_after - mask_raw_before, pattern_raw_after - pattern_raw_before)
            effective_step_rms = self._combined_rms(mask_after - mask_before, pattern_after - pattern_before)

            self.mask_tensor = mask_after
            self.pattern_tensor = pattern_after
            self._last_train_diagnostics = {
                "grad_rms": grad_rms,
                "raw_step_rms": raw_step_rms,
                "effective_step_rms": effective_step_rms,
            }

            return loss_ce, loss_reg, loss_combined, loss_acc

        self.train = train_step

    def generate_backdoor(
        self, x_val: np.ndarray, y_val: np.ndarray, y_target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[reportMissingImports]

        self.reset()
        datagen = ImageDataGenerator()
        gen = datagen.flow(x_val, y_val, batch_size=self.batch_size)
        mask_best: np.ndarray | None = None
        pattern_best: np.ndarray | None = None
        reg_best = float("inf")
        cost_set_counter = 0
        cost_up_counter = 0
        cost_down_counter = 0
        cost_up_flag = False
        cost_down_flag = False
        early_stop_counter = 0
        early_stop_reg_best = reg_best
        mini_batch_size = max(1, int(np.ceil(len(x_val) / max(1, int(self.batch_size)))))
        target_class = int(np.argmax(y_target))
        next_emit_pct = 0

        self._emit_progress_log(
            f"[art][nc] Generating backdoor for class {target_class}:   0%|{self._progress_bar(0)}| 0/{int(self.steps)} [starting]"
        )

        for step_idx in range(int(self.steps)):
            loss_reg_list = []
            loss_acc_list = []
            grad_rms_list = []
            raw_step_rms_list = []
            effective_step_rms_list = []

            for _ in range(mini_batch_size):
                x_batch, _ = next(gen)
                y_batch = np.repeat(np.expand_dims(y_target, axis=0), x_batch.shape[0], axis=0)
                _, batch_loss_reg, _, batch_loss_acc = self.train(x_batch, y_batch)
                batch_diag = self._last_train_diagnostics

                loss_reg_list.extend(list(tf.reshape(batch_loss_reg, [-1]).numpy()))
                loss_acc_list.extend(list(tf.reshape(batch_loss_acc, [-1]).numpy()))
                grad_rms_list.append(float(batch_diag.get("grad_rms", float("nan"))))
                raw_step_rms_list.append(float(batch_diag.get("raw_step_rms", float("nan"))))
                effective_step_rms_list.append(float(batch_diag.get("effective_step_rms", float("nan"))))

            avg_loss_reg = float(np.mean(loss_reg_list)) if loss_reg_list else float("nan")
            avg_loss_acc = float(np.mean(loss_acc_list)) if loss_acc_list else float("nan")
            avg_grad_rms = float(np.mean(grad_rms_list)) if grad_rms_list else float("nan")
            avg_raw_step_rms = float(np.mean(raw_step_rms_list)) if raw_step_rms_list else float("nan")
            avg_effective_step_rms = float(np.mean(effective_step_rms_list)) if effective_step_rms_list else float("nan")

            if avg_loss_acc >= self.attack_success_threshold and avg_loss_reg < reg_best:
                mask_best = self.mask_tensor.numpy()
                pattern_best = self.pattern_tensor.numpy()
                reg_best = avg_loss_reg

            if self.early_stop:  # pragma: no cover
                if reg_best < float("inf"):
                    if reg_best >= self.early_stop_threshold * early_stop_reg_best:
                        early_stop_counter += 1
                    else:
                        early_stop_counter = 0
                early_stop_reg_best = min(reg_best, early_stop_reg_best)

                if cost_down_flag and cost_up_flag and early_stop_counter >= self.early_stop_patience:
                    logger.info("Early stop")
                    break

            if avg_loss_acc >= self.attack_success_threshold:
                cost_set_counter += 1
                if cost_set_counter >= self.patience:
                    self.cost = self.init_cost
                    self.cost_tensor.assign(self.cost)
                    cost_up_counter = 0
                    cost_down_counter = 0
                    cost_up_flag = False
                    cost_down_flag = False
            else:
                cost_set_counter = 0

            if avg_loss_acc >= self.attack_success_threshold:
                cost_up_counter += 1
                cost_down_counter = 0
            else:
                cost_up_counter = 0
                cost_down_counter += 1

            if cost_up_counter >= self.patience:
                cost_up_counter = 0
                self.cost *= self.cost_multiplier_up
                self.cost_tensor.assign(self.cost)
                cost_up_flag = True
            elif cost_down_counter >= self.patience:
                cost_down_counter = 0
                self.cost /= self.cost_multiplier_down
                self.cost_tensor.assign(self.cost)
                cost_down_flag = True

            progress_pct = int(round(((step_idx + 1) / max(1, int(self.steps))) * 100.0))
            should_emit = (step_idx + 1) >= int(self.steps) or progress_pct >= next_emit_pct
            if should_emit:
                self._emit_progress_log(
                    f"[art][nc] Generating backdoor for class {target_class}: {progress_pct:3d}%|{self._progress_bar(progress_pct)}| {step_idx + 1}/{int(self.steps)} "
                    f"[acc={avg_loss_acc:.4f}, reg={avg_loss_reg:.6f}, cost={float(self.cost):.6f}, "
                    f"grad_rms={avg_grad_rms:.3e}, raw_step_rms={avg_raw_step_rms:.3e}, eff_step_rms={avg_effective_step_rms:.3e}]"
                )
                while next_emit_pct <= progress_pct:
                    next_emit_pct += self._progress_log_interval_pct

        if mask_best is None:
            mask_best = self.mask_tensor.numpy()
            pattern_best = self.pattern_tensor.numpy()

        if pattern_best is None:
            raise ValueError("Unexpected `None` detected.")

        fallback_reg = float(np.sum(np.abs(mask_best))) if np.isfinite(np.sum(np.abs(mask_best))) else float("nan")
        best_reg = reg_best if reg_best < float("inf") else fallback_reg
        self._emit_progress_log(
            f"[art][nc] Completed class {target_class}: best_mask_l1={best_reg:.6f}, attack_success_threshold={float(self.attack_success_threshold):.4f}"
        )
        return mask_best, pattern_best

    def outlier_detection(self, x_val: np.ndarray, y_val: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
        l1_norms = []
        masks = []
        patterns = []
        self._last_reverse_engineering_results = []
        num_classes = self.nb_classes
        for class_idx in range(num_classes):
            target_label = np.eye(num_classes, dtype=np.float32)[class_idx]
            mask, pattern = self.generate_backdoor(x_val, y_val, target_label)
            norm = float(np.sum(np.abs(mask)))
            l1_norms.append(norm)
            masks.append(mask)
            patterns.append(pattern)
            self._emit_progress_log(f"[art][nc] Class {class_idx} reverse engineering finished: mask_l1={norm:.6f}")

        consistency_constant = 1.4826
        median = np.median(l1_norms)
        mad = consistency_constant * np.median(np.abs(l1_norms - median))
        flagged_labels = []

        for class_idx in range(num_classes):
            anomaly_index = np.abs(l1_norms[class_idx] - median) / mad
            if l1_norms[class_idx] <= median and anomaly_index > 2:
                logger.warning("Detected potential backdoor in class: %s", str(class_idx))
                flagged_labels.append(class_idx)

        flagged_set = set(int(label) for label in flagged_labels)
        self._last_reverse_engineering_results = [
            {
                "label": int(class_idx),
                "mask": masks[class_idx],
                "pattern": patterns[class_idx],
                "mask_l1": float(l1_norms[class_idx]),
                "flagged": int(class_idx) in flagged_set,
            }
            for class_idx in range(num_classes)
        ]

        flagged_text = ", ".join(str(label) for label in flagged_labels) if flagged_labels else "none"
        self._emit_progress_log(f"[art][nc] Neural Cleanse flagged labels: {flagged_text}")
        return [(label, masks[label], patterns[label]) for label in flagged_labels]


def _normalize_norm(norm: int | float | str) -> int | float:
    if isinstance(norm, str):
        v = norm.strip().lower()
        if v in {"inf", "np.inf", "infinity"}:
            return np.inf
        try:
            if "." in v:
                return float(v)
            return int(v)
        except Exception as exc:
            raise ValueError(f"Unsupported norm value: {norm}") from exc

    if norm == np.inf:
        return np.inf

    if isinstance(norm, (int, float)):
        return norm

    raise ValueError(f"Unsupported norm type: {type(norm)}")


def _to_onehot(y_int: np.ndarray, nb_classes: int) -> np.ndarray:
    y_int = np.asarray(y_int, dtype=np.int64).reshape(-1)
    return np.eye(int(nb_classes), dtype=np.float32)[y_int]


def _normalize_preprocessing(preprocessing: Any) -> Any:
    if preprocessing is None:
        return (0.0, 1.0)

    if isinstance(preprocessing, tuple):
        return preprocessing

    mean = getattr(preprocessing, "mean", None)
    std = getattr(preprocessing, "std", None)
    if mean is not None and std is not None:
        return np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)

    return preprocessing


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _serialize_preprocessing(preprocessing: Any) -> Any:
    normalized = _normalize_preprocessing(preprocessing)
    if isinstance(normalized, tuple):
        return _json_ready(normalized)
    return {
        "type": type(normalized).__name__,
        "value": _json_ready(normalized),
    }


def _build_backdoor_examples_from_outliers(
    x_val: np.ndarray,
    y_val_oh: np.ndarray,
    outliers: List[Tuple[int, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean_data_list = []
    example_data_list = []
    example_labels_list = []

    y_idx = np.argmax(y_val_oh, axis=1)

    for backdoored_label, mask, pattern in outliers:
        class_mask = y_idx == int(backdoored_label)
        data_for_class = np.copy(x_val[class_mask])
        labels_for_class = np.copy(y_val_oh[class_mask])

        if data_for_class.size == 0:
            continue

        clean_data_list.append(np.copy(data_for_class))
        data_for_class = (1 - mask) * data_for_class + mask * pattern
        example_data_list.append(data_for_class)
        example_labels_list.append(labels_for_class)

    if example_data_list:
        clean_data = np.vstack(clean_data_list)
        example_data = np.vstack(example_data_list)
        example_labels = np.vstack(example_labels_list)
    else:
        clean_data = np.empty((0, *x_val.shape[1:]), dtype=x_val.dtype)
        example_data = np.empty((0, *x_val.shape[1:]), dtype=x_val.dtype)
        example_labels = np.empty((0, y_val_oh.shape[1]), dtype=y_val_oh.dtype)

    return clean_data, example_data, example_labels


def _apply_mitigation_without_redetect(
    nc: Any,
    clean_data: np.ndarray,
    backdoor_data: np.ndarray,
    backdoor_labels: np.ndarray,
    mitigation_types: List[str],
) -> Dict[str, Any]:
    requested_passes = int(NEURAL_CLEANSE_MITIGATION_PASSES)
    applied_passes: Dict[str, int] = {}
    if backdoor_data.size == 0:
        return {
            "requested_passes": requested_passes,
            "applied_passes": applied_passes,
        }

    ranked_indices = None
    if "pruning" in mitigation_types or "filtering" in mitigation_types:
        clean_activations = nc._get_penultimate_layer_activations(clean_data)
        backdoor_activations = nc._get_penultimate_layer_activations(backdoor_data)
        ranked_indices = np.argsort(np.sum(clean_activations - backdoor_activations, axis=0))

    for mitigation_type in mitigation_types:
        if mitigation_type == "unlearning":
            nc._fit_classifier(
                backdoor_data,
                backdoor_labels,
                batch_size=1,
                nb_epochs=requested_passes,
            )
            applied_passes[mitigation_type] = requested_passes

        elif mitigation_type == "pruning":
            if ranked_indices is None:
                continue
            applied_passes[mitigation_type] = 1
            clean_activations = nc._get_penultimate_layer_activations(clean_data)
            backdoor_effective = nc.check_backdoor_effective(backdoor_data, backdoor_labels)
            num_neurons_pruned = 0
            total_neurons = clean_activations.shape[1]

            while (
                backdoor_effective
                and num_neurons_pruned < 0.3 * total_neurons
                and num_neurons_pruned < len(ranked_indices)
            ):
                nc._prune_neuron_at_index(ranked_indices[num_neurons_pruned])
                num_neurons_pruned += 1
                backdoor_effective = nc.check_backdoor_effective(backdoor_data, backdoor_labels)

        elif mitigation_type == "filtering":
            if ranked_indices is None:
                continue
            applied_passes[mitigation_type] = 1
            clean_activations = nc._get_penultimate_layer_activations(clean_data)
            num_top = int(np.ceil(len(ranked_indices) * 0.01))
            nc.top_indices = ranked_indices[:num_top].tolist()

            avg_clean_activation = np.average(clean_activations[:, nc.top_indices], axis=0)
            std_clean_activation = np.std(clean_activations[:, nc.top_indices], axis=0)
            nc.activation_threshold = avg_clean_activation + 1 * std_clean_activation

    return {
        "requested_passes": requested_passes,
        "applied_passes": applied_passes,
    }


def run_neural_cleanse_mitigation(
    *,
    classifier,
    x_val: np.ndarray,
    y_val_int: np.ndarray,
    params: NeuralCleanseParams,
    log_callback: Callable[[str], None] | None = None,
) -> tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run ART KerasNeuralCleanse on top of an existing ART Keras classifier.

    Returns:
        - neural_cleanse_classifier: KerasNeuralCleanse instance (same model object, now mitigated)
        - metadata dict with flagged labels and generated backdoor summary
    """
    model = classifier._model
    normalized_preprocessing = _normalize_preprocessing(params.preprocessing)

    nc = ProgressLoggingKerasNeuralCleanse(
        model=model,
        use_logits=bool(params.use_logits),
        channels_first=bool(params.channels_first),
        clip_values=params.clip_values,
        preprocessing=normalized_preprocessing,
        input_layer=int(params.input_layer),
        output_layer=int(params.output_layer),
        steps=int(params.steps),
        init_cost=float(params.init_cost),
        norm=_normalize_norm(params.norm),
        learning_rate=float(params.learning_rate),
        attack_success_threshold=float(params.attack_success_threshold),
        patience=int(params.patience),
        early_stop=bool(params.early_stop),
        early_stop_threshold=float(params.early_stop_threshold),
        early_stop_patience=int(params.early_stop_patience),
        cost_multiplier=float(params.cost_multiplier),
        batch_size=int(params.batch_size),
        log_callback=log_callback,
    )

    y_val_oh = _to_onehot(y_val_int, nc.nb_classes)

    # Detect once and reuse the same reverse-engineered backdoors for mitigation.
    outliers = nc.outlier_detection(x_val, y_val_oh)
    reverse_engineering_results = list(getattr(nc, "_last_reverse_engineering_results", []) or [])
    flagged_labels = [int(item[0]) for item in outliers]
    clean_data, backdoor_data, backdoor_labels = _build_backdoor_examples_from_outliers(x_val, y_val_oh, outliers)

    backdoor_effective_before = False
    if isinstance(backdoor_data, np.ndarray) and backdoor_data.size > 0:
        backdoor_effective_before = bool(nc.check_backdoor_effective(backdoor_data, backdoor_labels))

    mitigation_types = [m for m in params.mitigation_types if m in {"unlearning", "pruning", "filtering"}]
    mitigation_summary = {
        "requested_passes": int(NEURAL_CLEANSE_MITIGATION_PASSES),
        "applied_passes": {},
    }
    if mitigation_types:
        mitigation_summary = _apply_mitigation_without_redetect(
            nc=nc,
            clean_data=clean_data,
            backdoor_data=backdoor_data,
            backdoor_labels=backdoor_labels,
            mitigation_types=mitigation_types,
        )
        if log_callback is not None:
            for mitigation_type in mitigation_types:
                applied_pass_count = int(dict(mitigation_summary.get("applied_passes") or {}).get(mitigation_type, 0))
                if applied_pass_count == int(NEURAL_CLEANSE_MITIGATION_PASSES):
                    log_callback(
                        f"[art][nc] mitigation={mitigation_type} applied_passes={applied_pass_count}"
                    )
                else:
                    log_callback(
                        f"[art][nc] mitigation={mitigation_type} requested_passes={int(NEURAL_CLEANSE_MITIGATION_PASSES)} "
                        f"applied_passes={applied_pass_count}"
                    )

    backdoor_effective_after = False
    if isinstance(backdoor_data, np.ndarray) and backdoor_data.size > 0:
        backdoor_effective_after = bool(nc.check_backdoor_effective(backdoor_data, backdoor_labels))

    meta: Dict[str, Any] = {
        "name": "KerasNeuralCleanse",
        "params": {
            "use_logits": bool(params.use_logits),
            "channels_first": bool(params.channels_first),
            "clip_values": _json_ready(params.clip_values),
            "preprocessing": _serialize_preprocessing(normalized_preprocessing),
            "input_layer": int(params.input_layer),
            "output_layer": int(params.output_layer),
            "steps": int(params.steps),
            "init_cost": float(params.init_cost),
            "norm": float(_normalize_norm(params.norm)) if _normalize_norm(params.norm) != np.inf else "inf",
            "learning_rate": float(params.learning_rate),
            "attack_success_threshold": float(params.attack_success_threshold),
            "patience": int(params.patience),
            "early_stop": bool(params.early_stop),
            "early_stop_threshold": float(params.early_stop_threshold),
            "early_stop_patience": int(params.early_stop_patience),
            "cost_multiplier": float(params.cost_multiplier),
            "batch_size": int(params.batch_size),
            "mitigation_types": mitigation_types,
            "mitigation_requested_passes": int(mitigation_summary.get("requested_passes") or NEURAL_CLEANSE_MITIGATION_PASSES),
            "mitigation_applied_passes": dict(mitigation_summary.get("applied_passes") or {}),
        },
        "flagged_labels": flagged_labels,
        "flagged_count": int(len(flagged_labels)),
        "generated_backdoor_count": int(backdoor_data.shape[0]) if isinstance(backdoor_data, np.ndarray) else 0,
        "backdoor_effective_before": bool(backdoor_effective_before),
        "backdoor_effective_after": bool(backdoor_effective_after),
        "reverse_engineering": [
            {
                "label": int(item.get("label", -1)),
                "mask_l1": float(item.get("mask_l1", 0.0)),
                "flagged": bool(item.get("flagged", False)),
            }
            for item in reverse_engineering_results
        ],
    }

    visualization_items: List[Dict[str, Any]] = []
    for item in reverse_engineering_results:
        mask = item.get("mask")
        pattern = item.get("pattern")
        if mask is None or pattern is None:
            continue
        visualization_items.append(
            {
                "label": int(item.get("label", -1)),
                "mask_l1": float(item.get("mask_l1", 0.0)),
                "flagged": bool(item.get("flagged", False)),
                "mask": np.asarray(mask, dtype=np.float32),
                "pattern": np.asarray(pattern, dtype=np.float32),
            }
        )

    return nc, meta, visualization_items
