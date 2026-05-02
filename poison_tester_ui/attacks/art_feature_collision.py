from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from art.attacks.poisoning import FeatureCollisionAttack


@dataclass
class FeatureCollisionParams:
    pp_poison: float = 0.1

    # ART params (match your signature)
    feature_layer: str | int = "flatten"
    learning_rate: float = 127500.0
    decay_coeff: float = 0.5
    stopping_tol: float = 1e-10
    obj_threshold: float | None = None
    num_old_obj: int = 40
    max_iter: int = 120
    similarity_coeff: float = 256.0
    watermark: float | None = None
    verbose: bool = True


def run_feature_collision_art(
    *,
    classifier,  # ART PyTorchClassifier (or compatible)
    x_train_nchw: np.ndarray,  # (N,C,H,W) float32
    y_train_int: np.ndarray,  # (N,)
    source_label: int,
    target_label: int,
    x_target_nchw: np.ndarray | None = None,
    target_split: str | None = None,
    target_index: int | None = None,
    target_true_label: int | None = None,
    params: FeatureCollisionParams,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, List[int], Dict[str, Any]]:
    rng = np.random.RandomState(seed)

    y = y_train_int.astype(np.int64)
    idx_source = np.where(y == int(source_label))[0]

    if idx_source.size == 0:
        raise ValueError(f"No samples found for source_label={source_label}")

    n_poison = max(1, int(round(float(params.pp_poison) * idx_source.size)))
    sel_source = rng.choice(idx_source, size=min(n_poison, idx_source.size), replace=False)

    if x_target_nchw is not None:
        x_target = np.asarray(x_target_nchw, dtype=np.float32)
        if x_target.ndim != 4 or x_target.shape[0] != 1:
            raise ValueError(f"x_target_nchw must have shape (1, C, H, W); received {x_target.shape}")
    else:
        idx_target = np.where(y == int(target_label))[0]
        if idx_target.size == 0:
            raise ValueError(f"No samples found for target_label={target_label}")
        target_index = int(rng.choice(idx_target, size=1)[0])
        target_split = target_split or "train"
        target_true_label = int(target_label)
        x_target = x_train_nchw[int(target_index) : int(target_index) + 1]  # (1,C,H,W)

    attack = FeatureCollisionAttack(
        classifier=classifier,
        target=x_target,
        feature_layer=params.feature_layer,
        learning_rate=float(params.learning_rate),
        decay_coeff=float(params.decay_coeff),
        stopping_tol=float(params.stopping_tol),
        obj_threshold=params.obj_threshold,
        num_old_obj=int(params.num_old_obj),
        max_iter=int(params.max_iter),
        similarity_coeff=float(params.similarity_coeff),
        watermark=params.watermark,
        verbose=bool(params.verbose),
    )

    x_out = np.copy(x_train_nchw)
    poisoned_indices: List[int] = []

    for i in sel_source.astype(int).tolist():
        x_base = x_train_nchw[i : i + 1]
        poisoned_x, poisoned_y = attack.poison(x=x_base, y=None)
        x_out[i] = poisoned_x[0]
        poisoned_indices.append(int(i))

    meta = {
        "name": "FeatureCollisionAttack",
        "poisoned_count": len(poisoned_indices),
        "poisoned_fraction_in_source": float(len(poisoned_indices) / max(1, idx_source.size)),
        "source_label": int(source_label),
        "target_label": int(target_label),
        "target_index": None if target_index is None else int(target_index),
        "target_split": target_split,
        "target_true_label": None if target_true_label is None else int(target_true_label),
        "params": params.__dict__,
    }

    # 預設不改 label（poisoning 只改 input）
    return x_out, np.copy(y_train_int), poisoned_indices, meta