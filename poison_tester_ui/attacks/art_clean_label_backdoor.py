from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np

from art.attacks.poisoning.clean_label_backdoor_attack import PoisoningAttackCleanLabelBackdoor
from poison_tester_ui.attacks.simple_image_mask_backdoor import SimpleImageMaskBackdoor


@dataclass
class CleanLabelBackdoorParams:
    pp_poison: float = 0.1
    norm: float | int | str = np.inf
    eps: float = 0.3
    eps_step: float = 0.1
    max_iter: int = 20
    num_random_init: int = 0

    location: str = "bottom-right"
    alpha: float = 1.0
    scale: float = 1.0


def one_hot(label: int, nb_classes: int) -> np.ndarray:
    y = np.zeros((1, nb_classes), dtype=np.float32)
    y[0, int(label)] = 1.0
    return y


def run_clean_label_backdoor_art(
    *,
    proxy_classifier,  # ART classifier with loss gradients (KerasClassifier)
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int | List[int],  # Can be single int or list of ints (or "all" for all classes)
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: CleanLabelBackdoorParams,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    """
    ART 的 PoisoningAttackCleanLabelBackdoor:
    - 支持单个目标标签或多个目标标签（列表）
    - 只會在 "target label(s)" 的資料子集合中挑 pp_poison 比例做 PGD + backdoor（labels 不變）
    - 它的 poison() 會回傳整個 data 與 labels（estimated_labels）；我們用 diff 來找 indices
    """
    np.random.seed(seed)

    nb_classes = proxy_classifier.nb_classes

    # Normalize target_label to list
    if isinstance(target_label, int):
        target_labels = [target_label]
    elif isinstance(target_label, list):
        target_labels = target_label
    else:
        raise ValueError(f"target_label must be int or list[int], got {type(target_label)}")

    backdoor = SimpleImageMaskBackdoor(
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        location=params.location,
        alpha=params.alpha,
        scale=getattr(params, "scale", 1.0),
    )

    # Start with original data
    x_poisoned_all = np.copy(x_train_nhwc)
    y_onehot = np.eye(nb_classes, dtype=np.float32)[y_train_int]
    all_poisoned_indices = set()

    # Apply attack for each target label
    for tgt_label in target_labels:
        attack = PoisoningAttackCleanLabelBackdoor(
            backdoor=backdoor,  # type: ignore[arg-type]
            proxy_classifier=proxy_classifier,
            target=one_hot(tgt_label, nb_classes),
            pp_poison=float(params.pp_poison),
            norm=params.norm,
            eps=float(params.eps),
            eps_step=float(params.eps_step),
            max_iter=int(params.max_iter),
            num_random_init=int(params.num_random_init),
        )

        # Run poison on current state
        x_poisoned_tgt, y_est = attack.poison(x_poisoned_all, y_onehot, broadcast=True)

        # Find changed indices for this target
        diff = np.abs(x_poisoned_tgt - x_poisoned_all)
        changed = (diff.reshape(diff.shape[0], -1).max(axis=1) > 1e-8)
        poisoned_in_tgt = np.where(changed)[0].astype(int)

        all_poisoned_indices.update(poisoned_in_tgt.tolist())
        x_poisoned_all = x_poisoned_tgt

    poisoned_indices = sorted(list(all_poisoned_indices))

    meta = {
        "poisoned_count": len(poisoned_indices),
        "poisoned_fraction": float(len(poisoned_indices) / max(1, x_train_nhwc.shape[0])),
        "target_labels": target_labels if len(target_labels) > 1 else target_labels[0],
        "num_target_labels": len(target_labels),
        "params": params.__dict__,
    }

    # labels 不改（clean-label）
    return x_poisoned_all, np.copy(y_train_int), poisoned_indices, meta