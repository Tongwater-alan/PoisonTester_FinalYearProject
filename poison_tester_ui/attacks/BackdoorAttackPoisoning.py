from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np

from art.attacks.poisoning import PoisoningAttackBackdoor
from poison_tester_ui.attacks.simple_image_mask_backdoor import SimpleImageMaskBackdoor


@dataclass
class BackdoorPoisoningParams:
    pp_poison: float = 0.1      # fraction of candidate pool to poison
    source_label: int = -1      # -1 = all non-target classes; >= 0 = specific source class
    location: str = "bottom-right"
    alpha: float = 1.0
    scale: float = 1.0


def _validate_backdoor_inputs(
    *,
    x_train: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: BackdoorPoisoningParams,
) -> np.ndarray:
    if x_train.ndim != 4:
        raise ValueError(f"x_train must be rank-4, got shape={x_train.shape}")

    y_train_int = np.asarray(y_train_int).astype(np.int64).reshape(-1)
    if x_train.shape[0] != y_train_int.shape[0]:
        raise ValueError(
            f"x_train/y_train length mismatch: {x_train.shape[0]} vs {y_train_int.shape[0]}"
        )

    if trigger_image is None or trigger_mask is None:
        raise ValueError("trigger_image and trigger_mask are required for Backdoor Poisoning")

    if y_train_int.size == 0:
        raise ValueError("y_train_int is empty")

    nb_classes = int(np.max(y_train_int)) + 1
    tgt = int(target_label)
    if tgt < 0 or tgt >= nb_classes:
        raise ValueError(f"target_label must be in [0, {nb_classes - 1}], got {tgt}")

    src = int(params.source_label)
    if src >= nb_classes:
        raise ValueError(f"source_label must be < {nb_classes}, got {src}")
    if src >= 0 and src == tgt:
        raise ValueError("source_label must differ from target_label for dirty-label backdoor")

    return y_train_int


def _run_backdoor_poisoning_impl(
    *,
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: BackdoorPoisoningParams,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    np.random.seed(seed)

    y_train_int = _validate_backdoor_inputs(
        x_train=x_train_nhwc,
        y_train_int=y_train_int,
        target_label=target_label,
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        params=params,
    )

    nb_classes = int(np.max(y_train_int)) + 1
    tgt = int(target_label)
    src = int(params.source_label)

    backdoor = SimpleImageMaskBackdoor(
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        location=params.location,
        alpha=params.alpha,
        scale=getattr(params, "scale", 1.0),
    )

    attack = PoisoningAttackBackdoor(perturbation=backdoor._perturbation)

    if src >= 0:
        pool_indices = np.where(y_train_int == src)[0]
    else:
        pool_indices = np.where(y_train_int != tgt)[0]

    base_meta = {
        "name": "BackdoorPoisoning",
        "attack_type": "dirty_label_backdoor",
        "target_label": tgt,
        "source_label": src,
        "pool_size": int(pool_indices.size),
        "params": params.__dict__,
    }

    if pool_indices.size == 0:
        meta = {
            **base_meta,
            "poisoned_count": 0,
            "poisoned_fraction": 0.0,
        }
        return np.copy(x_train_nhwc), np.copy(y_train_int), [], meta

    n_poison = max(1, int(np.floor(pool_indices.size * float(params.pp_poison))))
    rng = np.random.RandomState(seed)
    chosen = np.sort(rng.choice(pool_indices, size=n_poison, replace=False))

    y_target_oh = np.zeros((chosen.size, nb_classes), dtype=np.float32)
    y_target_oh[:, tgt] = 1.0

    x_poisoned_subset, y_poisoned_oh = attack.poison(
        x_train_nhwc[chosen], y_target_oh, broadcast=False
    )
    y_poisoned_subset = np.argmax(y_poisoned_oh, axis=1).astype(np.int64)

    x_out = np.copy(x_train_nhwc)
    y_out = np.copy(y_train_int)
    x_out[chosen] = x_poisoned_subset
    y_out[chosen] = y_poisoned_subset

    meta = {
        **base_meta,
        "poisoned_count": int(chosen.size),
        "poisoned_fraction": float(chosen.size / max(1, x_train_nhwc.shape[0])),
    }

    return x_out, y_out, chosen.tolist(), meta


def run_backdoor_poisoning_art(
    *,
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: BackdoorPoisoningParams,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    """
    Dirty-label backdoor attack based on ART PoisoningAttackBackdoor (Gu et al., 2017).

    Steps:
    1. Select pp_poison fraction from source_label class (or all non-target classes if source_label=-1)
    2. Apply trigger perturbation to chosen samples via PoisoningAttackBackdoor
    3. Re-label chosen samples to target_label  ← key difference from clean-label
    4. Return full dataset with poisoned samples inlined

    Paper: https://arxiv.org/abs/1708.06733
    """
    x_out, y_out, chosen, meta = _run_backdoor_poisoning_impl(
        x_train_nhwc=x_train_nhwc,
        y_train_int=y_train_int,
        target_label=target_label,
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        params=params,
        seed=seed,
    )
    return x_out, y_out, chosen, {**meta, "backend": "keras"}


def run_backdoor_poisoning_pytorch(
    *,
    x_train_nchw: np.ndarray,
    y_train_int: np.ndarray,
    target_label: int,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    params: BackdoorPoisoningParams,
    seed: int = 1234,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    if x_train_nchw.ndim != 4:
        raise ValueError(f"x_train_nchw must be rank-4, got shape={x_train_nchw.shape}")

    x_train_nhwc = np.transpose(np.asarray(x_train_nchw), (0, 2, 3, 1)).astype(np.float32)
    x_out_nhwc, y_out, chosen, meta = _run_backdoor_poisoning_impl(
        x_train_nhwc=x_train_nhwc,
        y_train_int=y_train_int,
        target_label=target_label,
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
        params=params,
        seed=seed,
    )
    x_out_nchw = np.transpose(x_out_nhwc, (0, 3, 1, 2)).astype(np.float32)
    return x_out_nchw, y_out, chosen, {**meta, "backend": "pytorch"}
