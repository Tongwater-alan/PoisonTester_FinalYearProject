from __future__ import annotations

from dataclasses import dataclass
import random
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from art.attacks.poisoning.sleeper_agent_attack import SleeperAgentAttack
from art.preprocessing.standardisation_mean_std.pytorch import StandardisationMeanStdPyTorch


@dataclass
class SleeperAgentParams:
	percent_poison: float = 0.1
	epsilon: float = 16.0 / 255.0
	max_trials: int = 1
	max_epochs: int = 250
	learning_rate_schedule: Tuple[List[float], List[int]] = (
		[0.1, 0.01, 0.001, 0.0001],
		[100, 150, 200, 220],
	)
	batch_size: int = 128
	verbose: int = 1
	patching_strategy: str = "random"
	selection_strategy: str = "random"
	retraining_factor: int = 1
	model_retrain: bool = False
	model_retraining_epoch: int = 1
	retrain_batch_size: int = 128
	scale: float = 1.0


def _to_onehot(y_int: np.ndarray, nb_classes: int) -> np.ndarray:
	y_flat = np.asarray(y_int, dtype=np.int64).reshape(-1)
	return np.eye(int(nb_classes), dtype=np.float32)[y_flat]


def _ensure_hwc_float01(img: np.ndarray) -> np.ndarray:
	x = np.asarray(img, dtype=np.float32)
	if x.ndim == 2:
		x = np.stack([x, x, x], axis=-1)
	if x.ndim == 3 and x.shape[-1] == 1:
		x = np.repeat(x, 3, axis=-1)
	if x.ndim == 3 and x.shape[-1] == 4:
		x = x[..., :3]
	if x.max() > 1.0 or x.min() < 0.0:
		x = np.clip(x, 0.0, 255.0) / 255.0
	else:
		x = np.clip(x, 0.0, 1.0)
	return x.astype(np.float32, copy=False)


def _ensure_hw_float01(mask: np.ndarray) -> np.ndarray:
	x = np.asarray(mask, dtype=np.float32)
	if x.ndim == 3:
		x = x[..., 0]
	if x.max() > 1.0 or x.min() < 0.0:
		x = np.clip(x, 0.0, 255.0) / 255.0
	else:
		x = np.clip(x, 0.0, 1.0)
	return x.astype(np.float32, copy=False)


def _resize_nn_hwc(img_hwc: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
	in_h, in_w = img_hwc.shape[:2]
	if in_h == out_h and in_w == out_w:
		return img_hwc.astype(np.float32, copy=False)
	ys = np.linspace(0, in_h - 1, out_h).astype(np.int64)
	xs = np.linspace(0, in_w - 1, out_w).astype(np.int64)
	return img_hwc[ys][:, xs, :].astype(np.float32, copy=False)


def _resize_nn_hw(mask_hw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
	in_h, in_w = mask_hw.shape
	if in_h == out_h and in_w == out_w:
		return mask_hw.astype(np.float32, copy=False)
	ys = np.linspace(0, in_h - 1, out_h).astype(np.int64)
	xs = np.linspace(0, in_w - 1, out_w).astype(np.int64)
	return mask_hw[ys][:, xs].astype(np.float32, copy=False)


def _prepare_patch_chw(
	*,
	trigger_image: np.ndarray,
	trigger_mask: np.ndarray,
	in_channels: int,
	scale: float,
) -> np.ndarray:
	trig = _ensure_hwc_float01(trigger_image)
	mask = _ensure_hw_float01(trigger_mask)

	if abs(float(scale) - 1.0) > 1e-6:
		out_h = max(1, int(round(trig.shape[0] * float(scale))))
		out_w = max(1, int(round(trig.shape[1] * float(scale))))
		trig = _resize_nn_hwc(trig, out_h, out_w)
		mask = _resize_nn_hw(mask, out_h, out_w)

	mask_bin = (mask > 0.5).astype(np.float32)
	active = np.argwhere(mask_bin > 0)
	if active.size > 0:
		top, left = active.min(axis=0)
		bottom, right = active.max(axis=0) + 1
		trig = trig[top:bottom, left:right, :]
		mask_bin = mask_bin[top:bottom, left:right]

	patch_hwc = trig * mask_bin[..., None]

	if in_channels == 1 and patch_hwc.shape[-1] == 3:
		weights = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32).reshape((1, 1, 3))
		patch_hwc = (patch_hwc * weights).sum(axis=-1, keepdims=True)
	elif in_channels == 3 and patch_hwc.shape[-1] == 1:
		patch_hwc = np.repeat(patch_hwc, 3, axis=-1)
	elif patch_hwc.shape[-1] != in_channels:
		raise ValueError(f"Patch channels {patch_hwc.shape[-1]} incompatible with input channels {in_channels}")

	return np.transpose(patch_hwc, (2, 0, 1)).astype(np.float32, copy=False)


def _select_trigger_indices(
	*,
	y_train_int: np.ndarray,
	source_label: int,
) -> np.ndarray:
	source_indices = np.where(np.asarray(y_train_int, dtype=np.int64).reshape(-1) == int(source_label))[0]
	if source_indices.size == 0:
		raise ValueError(f"source_label={source_label} not found in training data")
	return np.sort(source_indices.astype(np.int64, copy=False))


def _run_sleeper_attack_poison(
	*,
	attack: SleeperAgentAttack,
	x_trigger: np.ndarray,
	y_trigger: np.ndarray,
	x_train_nchw: np.ndarray,
	y_train_onehot: np.ndarray,
	x_test_nchw: np.ndarray,
	y_test_onehot: np.ndarray,
) -> Tuple[np.ndarray, str]:
	def _poison() -> np.ndarray:
		x_poisoned_full, _ = attack.poison(
			x_trigger=x_trigger,
			y_trigger=y_trigger,
			x_train=x_train_nchw,
			y_train=y_train_onehot,
			x_test=x_test_nchw,
			y_test=y_test_onehot,
		)
		return np.asarray(x_poisoned_full, dtype=np.float32)

	if sys.platform != "win32":
		return _poison(), "default"

	import torch

	original_loader = torch.utils.data.DataLoader

	class _SingleWorkerDataLoader(original_loader):
		def __init__(self, *args, **kwargs):
			kwargs["num_workers"] = 0
			kwargs["persistent_workers"] = False
			super().__init__(*args, **kwargs)

	torch.utils.data.DataLoader = _SingleWorkerDataLoader
	try:
		return _poison(), "single-worker-windows"
	finally:
		torch.utils.data.DataLoader = original_loader


def run_sleeper_agent_pytorch(
	*,
	classifier,
	x_train_nchw: np.ndarray,
	y_train_int: np.ndarray,
	x_test_nchw: np.ndarray,
	y_test_int: np.ndarray,
	target_label: int,
	source_label: int,
	trigger_image: np.ndarray,
	trigger_mask: np.ndarray,
	params: SleeperAgentParams,
	seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
	np.random.seed(seed)
	random.seed(seed)

	x_train_nchw = np.asarray(x_train_nchw, dtype=np.float32)
	x_test_nchw = np.asarray(x_test_nchw, dtype=np.float32)
	y_train_int = np.asarray(y_train_int, dtype=np.int64).reshape(-1)
	y_test_int = np.asarray(y_test_int, dtype=np.int64).reshape(-1)

	if x_train_nchw.ndim != 4:
		raise ValueError(f"x_train_nchw must be rank-4, got shape={x_train_nchw.shape}")
	if x_test_nchw.ndim != 4:
		raise ValueError(f"x_test_nchw must be rank-4, got shape={x_test_nchw.shape}")
	if x_train_nchw.shape[0] != y_train_int.shape[0]:
		raise ValueError("x_train_nchw and y_train_int length mismatch")
	if x_test_nchw.shape[0] != y_test_int.shape[0]:
		raise ValueError("x_test_nchw and y_test_int length mismatch")
	if int(source_label) == int(target_label):
		raise ValueError("source_label must differ from target_label for Sleeper Agent")
	if trigger_image is None or trigger_mask is None:
		raise ValueError("trigger_image and trigger_mask are required for Sleeper Agent")

	nb_classes = int(getattr(classifier, "nb_classes", int(np.max(y_train_int)) + 1))
	if int(target_label) < 0 or int(target_label) >= nb_classes:
		raise ValueError(f"target_label must be in [0, {nb_classes - 1}], got {target_label}")
	if int(source_label) < 0 or int(source_label) >= nb_classes:
		raise ValueError(f"source_label must be in [0, {nb_classes - 1}], got {source_label}")

	target_global_indices = np.where(y_train_int == int(target_label))[0].astype(np.int64)
	if target_global_indices.size == 0:
		raise ValueError(f"target_label={target_label} not found in training data")

	trigger_indices = _select_trigger_indices(
		y_train_int=y_train_int,
		source_label=int(source_label),
	)

	x_trigger = np.copy(x_train_nchw[trigger_indices])
	y_trigger = np.tile(_to_onehot(np.array([int(target_label)], dtype=np.int64), nb_classes), (x_trigger.shape[0], 1))
	y_train_onehot = _to_onehot(y_train_int, nb_classes)
	y_test_onehot = _to_onehot(y_test_int, nb_classes)

	patch = _prepare_patch_chw(
		trigger_image=trigger_image,
		trigger_mask=trigger_mask,
		in_channels=int(x_train_nchw.shape[1]),
		scale=float(params.scale),
	)

	if classifier.clip_values is None:
		clip_values = (0.0, 1.0)
	elif isinstance(classifier.clip_values, (tuple, list)) and len(classifier.clip_values) == 2:
		clip_values = (float(classifier.clip_values[0]), float(classifier.clip_values[1]))
	else:
		clip_values = (0.0, 1.0)

	device_name = getattr(getattr(classifier, "_device", None), "type", None) or "cpu"

	# ART SleeperAgentAttack requires StandardisationMeanStdPyTorch preprocessing;
	# wrap with identity (mean=0, std=1) if missing so normalisation is a no-op.
	if not isinstance(getattr(classifier, "preprocessing", None), StandardisationMeanStdPyTorch):
		from art.estimators.classification.pytorch import PyTorchClassifier as _PTC
		classifier = _PTC(
			model=classifier.model,
			loss=classifier._loss,
			optimizer=classifier._optimizer,
			input_shape=classifier.input_shape,
			nb_classes=classifier.nb_classes,
			clip_values=classifier.clip_values,
			channels_first=classifier.channels_first,
			preprocessing=StandardisationMeanStdPyTorch(mean=0.0, std=1.0),
			device_type=device_name,
		)

	attack = SleeperAgentAttack(
		classifier=classifier,
		percent_poison=float(params.percent_poison),
		patch=patch,
		indices_target=np.asarray(target_global_indices, dtype=np.int64),
		epsilon=float(params.epsilon),
		max_trials=int(params.max_trials),
		max_epochs=int(params.max_epochs),
		learning_rate_schedule=params.learning_rate_schedule,
		batch_size=int(params.batch_size),
		clip_values=clip_values,
		verbose=int(params.verbose),
		patching_strategy=str(params.patching_strategy),
		selection_strategy=str(params.selection_strategy),
		retraining_factor=int(params.retraining_factor),
		model_retrain=bool(params.model_retrain),
		model_retraining_epoch=int(params.model_retraining_epoch),
		class_source=int(source_label),
		class_target=int(target_label),
		device_name=str(device_name),
		retrain_batch_size=int(params.retrain_batch_size),
	)

	x_poisoned_full, dataloader_mode = _run_sleeper_attack_poison(
		attack=attack,
		x_trigger=x_trigger,
		y_trigger=y_trigger,
		x_train_nchw=x_train_nchw,
		y_train_onehot=y_train_onehot,
		x_test_nchw=x_test_nchw,
		y_test_onehot=y_test_onehot,
	)

	raw_poison_indices = np.asarray(attack.get_poison_indices())
	if raw_poison_indices.dtype == np.bool_:
		local_poison_indices = np.flatnonzero(raw_poison_indices)
	else:
		local_poison_indices = raw_poison_indices.astype(np.int64, copy=False).reshape(-1)
	if np.any(local_poison_indices < 0) or np.any(local_poison_indices >= target_global_indices.size):
		raise ValueError("SleeperAgentAttack returned invalid poison indices")

	poisoned_indices = np.sort(target_global_indices[local_poison_indices]).astype(np.int64)

	x_out = np.asarray(x_poisoned_full, dtype=np.float32)
	if x_out.shape != x_train_nchw.shape:
		raise ValueError(
			"SleeperAgentAttack returned unexpected poisoned train shape: "
			f"{x_out.shape} vs expected {x_train_nchw.shape}"
		)

	y_out = np.copy(y_train_int)

	meta = {
		"name": "SleeperAgentAttack",
		"backend": "pytorch",
		"attack_type": "clean_label_targeted_backdoor",
		"class_source": int(source_label),
		"class_target": int(target_label),
		"trigger_sample_count": int(trigger_indices.size),
		"target_pool_count": int(target_global_indices.size),
		"poisoned_count": int(poisoned_indices.size),
		"poisoned_fraction": float(poisoned_indices.size / max(1, x_train_nchw.shape[0])),
		"percent_poison_requested": float(params.percent_poison),
		"trigger_indices": trigger_indices.tolist(),
		"target_pool_indices_count": int(target_global_indices.size),
		"epsilon": float(params.epsilon),
		"max_trials": int(params.max_trials),
		"max_epochs": int(params.max_epochs),
		"batch_size": int(params.batch_size),
		"patch_shape_chw": list(patch.shape),
		"patching_strategy": str(params.patching_strategy),
		"selection_strategy": str(params.selection_strategy),
		"retraining_factor": int(params.retraining_factor),
		"model_retrain": bool(params.model_retrain),
		"model_retraining_epoch": int(params.model_retraining_epoch),
		"retrain_batch_size": int(params.retrain_batch_size),
		"dataloader_mode": str(dataloader_mode),
		"learning_rate_schedule": {
			"rates": list(params.learning_rate_schedule[0]),
			"epochs": list(params.learning_rate_schedule[1]),
		},
		"paper": "Souri et al. 2021 - Sleeper Agent: Scalable Hidden Trigger Backdoors for Neural Networks Trained from Scratch",
		"paper_link": "https://arxiv.org/abs/2106.08970",
		"params": {
			"percent_poison": float(params.percent_poison),
			"epsilon": float(params.epsilon),
			"max_trials": int(params.max_trials),
			"max_epochs": int(params.max_epochs),
			"batch_size": int(params.batch_size),
			"patching_strategy": str(params.patching_strategy),
			"selection_strategy": str(params.selection_strategy),
			"retraining_factor": int(params.retraining_factor),
			"model_retrain": bool(params.model_retrain),
			"model_retraining_epoch": int(params.model_retraining_epoch),
			"retrain_batch_size": int(params.retrain_batch_size),
			"dataloader_mode": str(dataloader_mode),
			"scale": float(params.scale),
		},
	}

	return x_out, y_out, poisoned_indices.tolist(), meta
