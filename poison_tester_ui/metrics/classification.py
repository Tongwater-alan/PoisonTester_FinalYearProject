from __future__ import annotations
from typing import Tuple, Dict, Any, Optional

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


ABSTAIN_LABEL = -1


def abstain_mask_from_probs_or_logits(pred: np.ndarray) -> np.ndarray:
    scores = np.asarray(pred)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    if scores.ndim != 2:
        raise ValueError(f"Expected prediction array with 2 dimensions, got shape={scores.shape}")
    if scores.shape[0] == 0:
        return np.empty((0,), dtype=bool)
    return np.all(np.isclose(scores, 0.0, atol=1e-12), axis=1)


def labels_from_probs_or_logits(pred: np.ndarray, *, abstain_label: int = ABSTAIN_LABEL) -> np.ndarray:
    scores = np.asarray(pred)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    if scores.ndim != 2:
        raise ValueError(f"Expected prediction array with 2 dimensions, got shape={scores.shape}")
    if scores.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    pred_label = np.argmax(scores, axis=1).astype(np.int64, copy=False)
    abstain_mask = abstain_mask_from_probs_or_logits(scores)
    if np.any(abstain_mask):
        pred_label = np.asarray(pred_label, dtype=np.int64).copy()
        pred_label[abstain_mask] = int(abstain_label)
    return pred_label


def accuracy_from_probs_or_logits(pred: np.ndarray, y_true_int: np.ndarray) -> float:
    pred_label = labels_from_probs_or_logits(pred)
    y_true = np.asarray(y_true_int, dtype=np.int64).reshape(-1)
    return float((pred_label == y_true).mean())


def asr_from_probs_or_logits(pred_triggered: np.ndarray, target_label: int) -> float:
    pred_label = labels_from_probs_or_logits(pred_triggered)
    return float((pred_label == int(target_label)).mean())


def abstain_rate_from_probs_or_logits(pred: np.ndarray) -> float:
    abstain_mask = abstain_mask_from_probs_or_logits(pred)
    if abstain_mask.size == 0:
        return float("nan")
    return float(abstain_mask.mean())


def accepted_accuracy_stats_from_probs_or_logits(
    pred: np.ndarray,
    y_true_int: np.ndarray,
    *,
    abstain_label: int = ABSTAIN_LABEL,
) -> Dict[str, Any]:
    pred_label = labels_from_probs_or_logits(pred, abstain_label=abstain_label)
    y_true = np.asarray(y_true_int, dtype=np.int64).reshape(-1)
    if pred_label.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"Prediction count and ground-truth count differ: pred={pred_label.shape[0]}, y_true={y_true.shape[0]}"
        )

    eval_count = int(pred_label.shape[0])
    accepted_mask = pred_label != int(abstain_label)
    accepted_count = int(np.sum(accepted_mask))
    abstain_count = int(eval_count - accepted_count)
    accepted_accuracy = float("nan")
    if accepted_count > 0:
        accepted_accuracy = float(np.mean(pred_label[accepted_mask] == y_true[accepted_mask]))

    return {
        "accepted_accuracy": accepted_accuracy,
        "accepted_count": accepted_count,
        "abstain_count": abstain_count,
        "eval_count": eval_count,
    }


def accepted_accuracy_from_probs_or_logits(
    pred: np.ndarray,
    y_true_int: np.ndarray,
    *,
    abstain_label: int = ABSTAIN_LABEL,
) -> float:
    stats = accepted_accuracy_stats_from_probs_or_logits(pred, y_true_int, abstain_label=abstain_label)
    return float(stats.get("accepted_accuracy", float("nan")))


def roc_auc_from_scores(is_poison_gt: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """
    is_poison_gt: 1=poison, 0=clean
    scores: higher means more suspicious (poison)
    """
    y = is_poison_gt.astype(int)
    if len(np.unique(y)) < 2:
        return {"auc": None, "fpr": [], "tpr": [], "thresholds": []}
    auc = float(roc_auc_score(y, scores))
    fpr, tpr, thr = roc_curve(y, scores)
    return {"auc": auc, "fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thr.tolist()}