from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from art.attacks.poisoning import PoisoningAttackSVM
from art.estimators.classification.scikitlearn import ScikitlearnSVC
from sklearn.svm import SVC


SUPPORTED_SVM_KERNELS = {"linear", "poly", "rbf"}


class SVMAttackInterrupted(RuntimeError):
	pass


@dataclass
class SVMClassifierParams:
	kernel: str = "linear"
	C: float = 1.0
	degree: int = 3
	gamma: str | float = "scale"
	coef0: float = 0.0
	tol: float = 1e-3
	max_iter: int = -1
	random_state: int | None = None


@dataclass
class SVMPoisoningParams:
	step: float = 0.01
	eps: float = 0.5
	max_iter: int = 100
	poison_fraction: float = 0.05
	poison_count: int | None = None
	source_class: int | None = None
	target_class: int | None = None
	verbose: bool = True


def _as_float32_matrix(x: np.ndarray, name: str) -> np.ndarray:
	x_arr = np.asarray(x, dtype=np.float32)
	if x_arr.ndim != 2:
		raise ValueError(f"{name} must be a 2D feature matrix, got shape={x_arr.shape}.")
	return x_arr


def _label_vector(y: np.ndarray, name: str) -> np.ndarray:
	y_arr = np.asarray(y)
	if y_arr.ndim == 2:
		if y_arr.shape[1] != 2:
			raise ValueError(f"{name} one-hot labels must have shape (N, 2), got {y_arr.shape}.")
		return np.argmax(y_arr, axis=1).astype(np.int64)
	if y_arr.ndim != 1:
		raise ValueError(f"{name} must be a 1D label vector or binary one-hot matrix, got shape={y_arr.shape}.")
	return y_arr.reshape(-1)


def _json_scalar(value: Any) -> Any:
	if isinstance(value, np.generic):
		return value.item()
	return value


def _encode_binary_labels(
	y_train: np.ndarray,
	y_val: np.ndarray,
	y_test: np.ndarray | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, Dict[Any, int], Dict[int, Any]]:
	train_vec = _label_vector(y_train, "y_train")
	val_vec = _label_vector(y_val, "y_val")
	test_vec = None if y_test is None else _label_vector(y_test, "y_test")

	unique_train = list(np.unique(train_vec))
	if len(unique_train) != 2:
		raise ValueError(
			f"PoisoningAttackSVM in this tool only supports binary labels; y_train has classes={[_json_scalar(v) for v in unique_train]}."
		)

	label_to_int = {label: idx for idx, label in enumerate(unique_train)}
	int_to_label = {idx: _json_scalar(label) for label, idx in label_to_int.items()}

	def _encode(vec: np.ndarray, name: str) -> np.ndarray:
		encoded = []
		for value in vec:
			if value not in label_to_int:
				raise ValueError(
					f"{name} contains label {_json_scalar(value)} not present in y_train binary mapping {[_json_scalar(v) for v in unique_train]}."
				)
			encoded.append(label_to_int[value])
		return np.asarray(encoded, dtype=np.int64)

	y_train_int = _encode(train_vec, "y_train")
	y_val_int = _encode(val_vec, "y_val")
	y_test_int = None if test_vec is None else _encode(test_vec, "y_test")
	return y_train_int, y_val_int, y_test_int, label_to_int, int_to_label


def _to_one_hot(y_int: np.ndarray) -> np.ndarray:
	y_arr = np.asarray(y_int, dtype=np.int64).reshape(-1)
	return np.eye(2, dtype=np.float32)[y_arr]


def _validate_feature_dims(x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray | None) -> None:
	expected_dim = x_train.shape[1]
	if x_val.shape[1] != expected_dim:
		raise ValueError(f"x_val feature dimension mismatch: expected {expected_dim}, got {x_val.shape[1]}.")
	if x_test is not None and x_test.shape[1] != expected_dim:
		raise ValueError(f"x_test feature dimension mismatch: expected {expected_dim}, got {x_test.shape[1]}.")


def _resolve_clip_values(x_train: np.ndarray, clip_values: Tuple[float, float] | None) -> Tuple[float, float]:
	if clip_values is not None:
		clip_min, clip_max = float(clip_values[0]), float(clip_values[1])
		if clip_min >= clip_max:
			raise ValueError(f"clip_values must satisfy min < max, got {clip_values}.")
		return clip_min, clip_max
	clip_min = float(np.min(x_train))
	clip_max = float(np.max(x_train))
	if clip_min == clip_max:
		clip_max = clip_min + 1.0
	return clip_min, clip_max


def _build_art_svm_classifier(
	*,
	svm_params: SVMClassifierParams,
	clip_values: Tuple[float, float],
) -> ScikitlearnSVC:
	kernel = str(svm_params.kernel).strip()
	if kernel not in SUPPORTED_SVM_KERNELS:
		raise ValueError(f"Unsupported SVM kernel '{kernel}'. Supported kernels: {sorted(SUPPORTED_SVM_KERNELS)}.")

	model = SVC(
		C=float(svm_params.C),
		kernel=kernel,
		degree=int(svm_params.degree),
		gamma=svm_params.gamma,
		coef0=float(svm_params.coef0),
		tol=float(svm_params.tol),
		max_iter=int(svm_params.max_iter),
		random_state=svm_params.random_state,
	)
	return ScikitlearnSVC(model=model, clip_values=clip_values)


def _predict_labels(classifier: ScikitlearnSVC, x: np.ndarray) -> np.ndarray:
	pred = classifier.predict(x)
	if pred.ndim != 2 or pred.shape[1] != 2:
		raise ValueError(f"Expected binary one-hot predictions of shape (N, 2), got {pred.shape}.")
	return np.argmax(pred, axis=1).astype(np.int64)


def _accuracy(classifier: ScikitlearnSVC, x: np.ndarray | None, y_int: np.ndarray | None) -> float | None:
	if x is None or y_int is None:
		return None
	pred = _predict_labels(classifier, x)
	return float(np.mean(pred == np.asarray(y_int, dtype=np.int64).reshape(-1)))


def _target_rate(classifier: ScikitlearnSVC, x: np.ndarray, desired_labels: np.ndarray) -> float:
	pred = _predict_labels(classifier, x)
	desired = np.asarray(desired_labels, dtype=np.int64).reshape(-1)
	return float(np.mean(pred == desired))


def _resolve_poison_seed_indices(
	*,
	y_train_int: np.ndarray,
	poison_params: SVMPoisoningParams,
	poison_seed_indices: Sequence[int] | None,
	seed: int,
) -> np.ndarray:
	n_train = int(y_train_int.shape[0])
	if poison_seed_indices is not None:
		indices = np.asarray(list(poison_seed_indices), dtype=np.int64).reshape(-1)
		if indices.size == 0:
			raise ValueError("poison_seed_indices must not be empty when provided.")
		if np.any(indices < 0) or np.any(indices >= n_train):
			raise ValueError("poison_seed_indices contains out-of-range values.")
		if len(np.unique(indices)) != int(indices.size):
			raise ValueError("poison_seed_indices must be unique.")
		return indices

	if poison_params.poison_count is not None:
		poison_count = int(poison_params.poison_count)
	else:
		poison_fraction = float(poison_params.poison_fraction)
		if not (0.0 < poison_fraction <= 1.0):
			raise ValueError(f"poison_fraction must be in (0, 1], got {poison_fraction}.")
		poison_count = max(1, int(np.ceil(n_train * poison_fraction)))

	candidate_indices = np.arange(n_train, dtype=np.int64)
	if poison_params.source_class is not None:
		source_class = int(poison_params.source_class)
		candidate_indices = candidate_indices[y_train_int == source_class]
		if candidate_indices.size == 0:
			raise ValueError(f"No training samples found for source_class={source_class}.")

	if poison_count <= 0:
		raise ValueError(f"poison_count must be positive, got {poison_count}.")
	if poison_count > int(candidate_indices.size):
		raise ValueError(
			f"Requested poison_count={poison_count} exceeds candidate pool size={int(candidate_indices.size)}."
		)

	rng = np.random.default_rng(seed)
	return np.sort(rng.choice(candidate_indices, size=poison_count, replace=False).astype(np.int64))


def _resolve_target_labels(
	*,
	clean_seed_labels: np.ndarray,
	poison_params: SVMPoisoningParams,
) -> np.ndarray:
	clean_labels = np.asarray(clean_seed_labels, dtype=np.int64).reshape(-1)
	if poison_params.target_class is None:
		return 1 - clean_labels
	target_class = int(poison_params.target_class)
	if target_class not in (0, 1):
		raise ValueError(f"target_class must be 0 or 1 after binary remapping, got {target_class}.")
	return np.full(clean_labels.shape, target_class, dtype=np.int64)


def _raise_if_interrupted(interrupt_check: Callable[[], bool] | None) -> None:
	if interrupt_check is not None and interrupt_check():
		raise SVMAttackInterrupted("SVM poisoning interrupted at a safe checkpoint.")


def _generate_attack_point_interruptible(
	attack: PoisoningAttackSVM,
	x_attack: np.ndarray,
	y_attack: np.ndarray,
	interrupt_check: Callable[[], bool] | None = None,
) -> np.ndarray:
	from sklearn.preprocessing import normalize

	if attack.y_train is None or attack.x_train is None:
		raise ValueError("`x_train` and `y_train` cannot be None for generating an attack point.")

	poisoned_model = attack.estimator.model
	y_t = np.argmax(attack.y_train, axis=1)
	poisoned_model.fit(attack.x_train, y_t)
	y_a = np.argmax(y_attack)
	attack_point = np.expand_dims(x_attack, axis=0)
	var_g = poisoned_model.decision_function(attack.x_val)
	k_values = np.where(-var_g > 0)
	new_p = np.sum(var_g[k_values])
	old_p = np.copy(new_p)
	i = 0

	while new_p - old_p < attack.eps and i < attack.max_iter:
		_raise_if_interrupted(interrupt_check)
		old_p = new_p
		poisoned_input = np.vstack([attack.x_train, attack_point])
		poisoned_labels = np.append(y_t, y_a)
		poisoned_model.fit(poisoned_input, poisoned_labels)

		unit_grad = normalize(attack.attack_gradient(attack_point))
		attack_point += attack.step * unit_grad
		lower, upper = attack.estimator.clip_values
		new_attack = np.clip(attack_point, lower, upper)
		new_g = poisoned_model.decision_function(attack.x_val)
		k_values = np.where(-new_g > 0)
		new_p = np.sum(new_g[k_values])
		i += 1
		attack_point = new_attack

	_raise_if_interrupted(interrupt_check)
	poisoned_input = np.vstack([attack.x_train, attack_point])
	poisoned_labels = np.append(y_t, y_a)
	poisoned_model.fit(poisoned_input, poisoned_labels)
	return attack_point


def run_svm_poisoning_attack(
	*,
	x_train: np.ndarray,
	y_train: np.ndarray,
	x_val: np.ndarray,
	y_val: np.ndarray,
	x_test: np.ndarray | None = None,
	y_test: np.ndarray | None = None,
	svm_params: SVMClassifierParams | None = None,
	poison_params: SVMPoisoningParams | None = None,
	poison_seed_indices: Sequence[int] | None = None,
	clip_values: Tuple[float, float] | None = None,
	seed: int = 1234,
	interrupt_check: Callable[[], bool] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
	svm_params = svm_params or SVMClassifierParams()
	poison_params = poison_params or SVMPoisoningParams()

	x_train_arr = _as_float32_matrix(x_train, "x_train")
	x_val_arr = _as_float32_matrix(x_val, "x_val")
	x_test_arr = None if x_test is None else _as_float32_matrix(x_test, "x_test")
	_validate_feature_dims(x_train_arr, x_val_arr, x_test_arr)

	y_train_int, y_val_int, y_test_int, _label_to_int, int_to_label = _encode_binary_labels(y_train, y_val, y_test)
	y_train_oh = _to_one_hot(y_train_int)
	y_val_oh = _to_one_hot(y_val_int)

	clip_bounds = _resolve_clip_values(x_train_arr, clip_values)

	base_classifier = _build_art_svm_classifier(svm_params=svm_params, clip_values=clip_bounds)
	base_classifier.fit(x_train_arr, y_train_oh)

	selected_seed_indices = _resolve_poison_seed_indices(
		y_train_int=y_train_int,
		poison_params=poison_params,
		poison_seed_indices=poison_seed_indices,
		seed=seed,
	)
	clean_seed_labels = y_train_int[selected_seed_indices]
	poison_target_labels = _resolve_target_labels(
		clean_seed_labels=clean_seed_labels,
		poison_params=poison_params,
	)

	if poison_params.source_class is not None and poison_params.target_class is not None:
		if int(poison_params.source_class) == int(poison_params.target_class):
			raise ValueError("source_class and target_class must differ for a targeted poison setup.")

	attack = PoisoningAttackSVM(
		classifier=base_classifier,
		step=float(poison_params.step),
		eps=float(poison_params.eps),
		x_train=x_train_arr,
		y_train=y_train_oh,
		x_val=x_val_arr,
		y_val=y_val_oh,
		max_iter=int(poison_params.max_iter),
		verbose=bool(poison_params.verbose),
	)

	poison_seed_x = x_train_arr[selected_seed_indices]
	poison_target_oh = _to_one_hot(poison_target_labels)

	# Capture baseline metrics BEFORE attack.poison() because ART's
	# PoisoningAttackSVM.generate_attack_point() mutates base_classifier.model
	# in-place via repeated .fit() calls.
	baseline_metrics = {
		"train_acc": _accuracy(base_classifier, x_train_arr, y_train_int),
		"val_acc": _accuracy(base_classifier, x_val_arr, y_val_int),
		"test_acc": _accuracy(base_classifier, x_test_arr, y_test_int),
		"target_rate_on_clean_seed_points": _target_rate(base_classifier, poison_seed_x, poison_target_labels),
	}

	all_poison: List[np.ndarray] = []
	train_data = np.copy(attack.x_train)
	train_labels = np.copy(attack.y_train)
	for attack_point, attack_label in zip(poison_seed_x, poison_target_oh):
		_raise_if_interrupted(interrupt_check)
		attack.x_train = train_data
		attack.y_train = train_labels
		poison = _generate_attack_point_interruptible(
			attack,
			attack_point,
			attack_label,
			interrupt_check=interrupt_check,
		)
		all_poison.append(poison)
		train_data = np.vstack([train_data, poison])
		train_labels = np.vstack([train_labels, attack_label])

	poison_x = np.array(all_poison, dtype=np.float32).reshape((len(poison_seed_x), x_train_arr.shape[1]))
	poison_y_oh = poison_target_oh.astype(np.float32, copy=False)

	x_train_poisoned = np.vstack([x_train_arr, poison_x.astype(np.float32, copy=False)])
	y_train_poisoned_oh = np.vstack([y_train_oh, poison_y_oh.astype(np.float32, copy=False)])
	y_train_poisoned_int = np.argmax(y_train_poisoned_oh, axis=1).astype(np.int64)
	poisoned_indices = list(range(int(x_train_arr.shape[0]), int(x_train_poisoned.shape[0])))

	poisoned_classifier = _build_art_svm_classifier(svm_params=svm_params, clip_values=clip_bounds)
	poisoned_classifier.fit(x_train_poisoned, y_train_poisoned_oh)
	poisoned_metrics = {
		"train_acc": _accuracy(poisoned_classifier, x_train_poisoned, y_train_poisoned_int),
		"val_acc": _accuracy(poisoned_classifier, x_val_arr, y_val_int),
		"test_acc": _accuracy(poisoned_classifier, x_test_arr, y_test_int),
		"target_rate_on_clean_seed_points": _target_rate(poisoned_classifier, poison_seed_x, poison_target_labels),
		"target_rate_on_poison_points": _target_rate(poisoned_classifier, poison_x, poison_target_labels),
	}

	attack_meta: Dict[str, Any] = {
		"name": "PoisoningAttackSVM",
		"backend": "scikit-learn",
		"attack_type": "svm_poisoning",
		"binary_only": True,
		"original_train_size": int(x_train_arr.shape[0]),
		"poisoned_train_size": int(x_train_poisoned.shape[0]),
		"poison_count": int(len(poisoned_indices)),
		"effective_poison_fraction": float(len(poisoned_indices) / max(1, int(x_train_poisoned.shape[0]))),
		"selected_seed_indices": selected_seed_indices.astype(int).tolist(),
		"poisoned_indices": poisoned_indices,
		"clean_seed_labels_internal": clean_seed_labels.astype(int).tolist(),
		"poison_target_labels_internal": poison_target_labels.astype(int).tolist(),
		"poison_target_labels_original": [int_to_label[int(v)] for v in poison_target_labels.astype(int).tolist()],
		"clip_values": [float(clip_bounds[0]), float(clip_bounds[1])],
		"label_mapping": {
			"internal_to_original": {str(k): _json_scalar(v) for k, v in int_to_label.items()},
		},
		"svm_params": asdict(svm_params),
		"attack_params": asdict(poison_params),
		"baseline_metrics": baseline_metrics,
		"poisoned_metrics": poisoned_metrics,
	}

	return x_train_poisoned, y_train_poisoned_int, poisoned_indices, attack_meta


__all__ = [
	"SVMClassifierParams",
	"SVMAttackInterrupted",
	"SVMPoisoningParams",
	"run_svm_poisoning_attack",
]
