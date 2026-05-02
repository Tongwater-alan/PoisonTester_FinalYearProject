from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np

from art.attacks.poisoning import GradientMatchingAttack
from poison_tester_ui.attacks.simple_image_mask_backdoor import SimpleImageMaskBackdoor


@dataclass
class GradientMatchingParams:
    """Parameters for Gradient Matching Clean-Label Poisoning Attack (Witches' Brew)."""
    percent_poison: float = 0.1  # Fraction of training data to poison [0, 1]
    epsilon: float = 0.1        # L-inf perturbation budget
    max_trials: int = 8         # Maximum number of restarts to optimize poison
    max_epochs: int = 250       # Maximum epochs to optimize per trial
    # learning_rate_schedule: tuple of (learning_rates_list, epochs_list)
    learning_rate_schedule: Tuple[List[float], List[int]] = (
        [0.1, 0.01, 0.001, 0.0001],
        [100, 150, 200, 220],
    )
    batch_size: int = 128       # Batch size for optimization


def run_gradient_matching_attack(
    *,
    classifier,  # ART KerasClassifier
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    params: GradientMatchingParams,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    """
    Gradient Matching Clean-Label Poisoning Attack (Witches' Brew).
    
    Optimizes a portion of training samples to make a model classify trigger samples
    as the target label by matching gradients, while keeping the labels unchanged
    (clean-label attack).

    Paper: Geiping et al. 2020 "Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching"
    Link: https://arxiv.org/abs/2009.02276

    Args:
        classifier: ART KerasClassifier with loss gradient support
        x_train_nhwc: Training data (N, H, W, C)
        y_train_int: Training labels (N,)
        target_label: Target class for trigger samples
        trigger_image: Trigger pattern (H, W, C)
        trigger_mask: Trigger mask (H, W, 1) - white regions apply trigger
        trigger_location: Position of trigger to apply
        trigger_alpha: Transparency of trigger (0-1)
        trigger_scale: Scale of trigger relative to image
        params: GradientMatchingParams
        seed: Random seed

    Returns:
        Tuple of:
        - x_poisoned: Poisoned training data with same shape as x_train_nhwc
        - y_poisoned: Labels (unchanged from y_train)
        - poisoned_indices: List of indices that were poisoned
        - metadata: Dict with attack statistics
    """
    np.random.seed(seed)

    # Create trigger samples from clean training data
    backdoor = SimpleImageMaskBackdoor(
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        location=trigger_location,
        alpha=trigger_alpha,
        scale=trigger_scale,
    )

    # Find a representative sample with target label to use as trigger base
    target_indices = np.where(y_train_int == int(target_label))[0]
    if target_indices.size == 0:
        # If no target label exists, raise error
        raise ValueError(
            f"Target label {target_label} not found in training data. "
            f"Available labels: {np.unique(y_train_int).tolist()}"
        )

    # Create trigger samples by applying trigger to target label samples
    # Use a small subset to avoid computational overhead
    n_trigger_samples = min(10, target_indices.size // 2)
    trigger_sample_indices = target_indices[:n_trigger_samples]
    
    # Apply trigger pattern to target samples
    x_trigger_list = []
    for idx in trigger_sample_indices:
        x_triggered = backdoor.poison(x_train_nhwc[idx : idx + 1], broadcast=False)[0]
        x_trigger_list.append(x_triggered[0])
    
    x_trigger = np.array(x_trigger_list, dtype=np.float32)
    y_trigger = np.full((x_trigger.shape[0],), int(target_label), dtype=np.int64)

    # Validate and set clip_values
    if classifier.clip_values is None:
        clip_values = (0.0, 1.0)
    elif isinstance(classifier.clip_values, (tuple, list)) and len(classifier.clip_values) == 2:
        clip_values = tuple(float(v) for v in classifier.clip_values)
    else:
        clip_values = (0.0, 1.0)

    # Initialize attack
    attack = GradientMatchingAttack(
        classifier=classifier,
        percent_poison=float(params.percent_poison),
        epsilon=float(params.epsilon),
        max_trials=int(params.max_trials),
        max_epochs=int(params.max_epochs),
        learning_rate_schedule=params.learning_rate_schedule,
        batch_size=int(params.batch_size),
        clip_values=clip_values,
        verbose=1,
    )

    # Run poisoning attack
    # The attack optimizes a portion of x_train to misclassify x_trigger as y_trigger
    # while keeping y_train labels unchanged
    x_poisoned, y_poisoned = attack.poison(
        x_trigger=x_trigger,
        y_trigger=y_trigger,
        x_train=x_train_nhwc,
        y_train=y_train_int,
    )

    # Determine which samples were modified (poisoned)
    # Compare poisoned data with original training data
    diff = np.max(np.abs(x_poisoned - x_train_nhwc), axis=(1, 2, 3))
    poisoned_indices = np.where(diff > 1e-6)[0].tolist()

    # Metadata
    meta = {
        "name": "GradientMatchingAttack",
        "attack_type": "clean_label_poisoning",
        "target_label": int(target_label),
        "trigger_samples_count": int(x_trigger.shape[0]),
        "poisoned_count": len(poisoned_indices),
        "poisoned_fraction": float(len(poisoned_indices) / max(1, x_train_nhwc.shape[0])),
        "percent_poison_requested": float(params.percent_poison),
        "epsilon": float(params.epsilon),
        "max_trials": int(params.max_trials),
        "max_epochs": int(params.max_epochs),
        "batch_size": int(params.batch_size),
        "paper": "Geiping et al. 2020 - Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching",
        "paper_link": "https://arxiv.org/abs/2009.02276",
        "params": {
            "percent_poison": float(params.percent_poison),
            "epsilon": float(params.epsilon),
            "max_trials": int(params.max_trials),
            "max_epochs": int(params.max_epochs),
        },
    }

    return x_poisoned, y_poisoned, poisoned_indices, meta


def run_gradient_matching_attack_pytorch(
    *,
    classifier,  # ART PyTorchClassifier
    x_train_nchw: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    params: GradientMatchingParams,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    """PyTorchClassifier version of Gradient Matching attack.

    This path is NCHW-native for ART PyTorchClassifier.
    """
    np.random.seed(seed)

    backdoor = SimpleImageMaskBackdoor(
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        location=trigger_location,
        alpha=trigger_alpha,
        scale=trigger_scale,
    )

    target_indices = np.where(y_train_int == int(target_label))[0]
    if target_indices.size == 0:
        raise ValueError(
            f"Target label {target_label} not found in training data. "
            f"Available labels: {np.unique(y_train_int).tolist()}"
        )

    n_trigger_samples = max(1, min(10, target_indices.size // 2 if target_indices.size > 1 else 1))
    trigger_sample_indices = target_indices[:n_trigger_samples]

    x_trigger_list = []
    for idx in trigger_sample_indices:
        sample_nhwc = np.transpose(x_train_nchw[idx : idx + 1], (0, 2, 3, 1)).astype(np.float32)
        x_triggered_nhwc = backdoor.poison(sample_nhwc, broadcast=False)[0]
        x_trigger_list.append(np.transpose(x_triggered_nhwc[0], (2, 0, 1)))

    x_trigger = np.array(x_trigger_list, dtype=np.float32)
    y_trigger = np.full((x_trigger.shape[0],), int(target_label), dtype=np.int64)

    if classifier.clip_values is None:
        clip_values = (0.0, 1.0)
    elif isinstance(classifier.clip_values, (tuple, list)) and len(classifier.clip_values) == 2:
        clip_values = tuple(float(v) for v in classifier.clip_values)
    else:
        clip_values = (0.0, 1.0)

    attack = GradientMatchingAttack(
        classifier=classifier,
        percent_poison=float(params.percent_poison),
        epsilon=float(params.epsilon),
        max_trials=int(params.max_trials),
        max_epochs=int(params.max_epochs),
        learning_rate_schedule=params.learning_rate_schedule,
        batch_size=int(params.batch_size),
        clip_values=clip_values,
        verbose=1,
    )

    x_poisoned, y_poisoned = attack.poison(
        x_trigger=x_trigger,
        y_trigger=y_trigger,
        x_train=x_train_nchw,
        y_train=y_train_int,
    )

    diff = np.max(np.abs(x_poisoned - x_train_nchw), axis=(1, 2, 3))
    poisoned_indices = np.where(diff > 1e-6)[0].tolist()

    meta = {
        "name": "GradientMatchingAttack",
        "backend": "pytorch",
        "attack_type": "clean_label_poisoning",
        "target_label": int(target_label),
        "trigger_samples_count": int(x_trigger.shape[0]),
        "poisoned_count": len(poisoned_indices),
        "poisoned_fraction": float(len(poisoned_indices) / max(1, x_train_nchw.shape[0])),
        "percent_poison_requested": float(params.percent_poison),
        "epsilon": float(params.epsilon),
        "max_trials": int(params.max_trials),
        "max_epochs": int(params.max_epochs),
        "batch_size": int(params.batch_size),
        "paper": "Geiping et al. 2020 - Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching",
        "paper_link": "https://arxiv.org/abs/2009.02276",
        "params": {
            "percent_poison": float(params.percent_poison),
            "epsilon": float(params.epsilon),
            "max_trials": int(params.max_trials),
            "max_epochs": int(params.max_epochs),
        },
    }

    return x_poisoned, y_poisoned, poisoned_indices, meta
