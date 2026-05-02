from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

import numpy as np
from art.defences.detector.poison.spectral_signature_defense import SpectralSignatureDefense


@dataclass
class SpectralParams:
    expected_pp_poison: float = 0.1
    batch_size: int = 128
    eps_multiplier: float = 1.5


def _compute_top_singular_vectors(
    *,
    classifier,
    x_train: np.ndarray,
    y_train_int: np.ndarray,
    params: SpectralParams,
) -> tuple[int | None, str | None, List[Dict[str, Any]]]:
    if classifier.layer_names is None:
        return None, None, []

    layer_names = list(classifier.layer_names)
    if not layer_names:
        return None, None, []

    layer_index = int(len(layer_names) - 1)
    layer_name = str(layer_names[layer_index])
    features = classifier.get_activations(
        x_train,
        layer=layer_index,
        batch_size=int(params.batch_size),
    )
    if not isinstance(features, np.ndarray):
        return layer_index, layer_name, []

    feature_matrix = np.reshape(features, (features.shape[0], -1)).astype(np.float32, copy=False)
    y_train_arr = np.asarray(y_train_int, dtype=np.int64).reshape(-1)
    num_classes = int(getattr(classifier, "nb_classes", 0) or 0)
    top_vectors: List[Dict[str, Any]] = []
    score_quantile = max(1.0 - (float(params.eps_multiplier) * float(params.expected_pp_poison)), 0.0)

    for class_index in range(max(0, num_classes)):
        class_mask = y_train_arr == int(class_index)
        class_features = feature_matrix[class_mask]
        if class_features.size == 0:
            continue

        centered_features = class_features - np.mean(class_features, axis=0, keepdims=True)
        try:
            _, singular_values, right_vectors = np.linalg.svd(centered_features, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if right_vectors.size == 0:
            continue

        scores = SpectralSignatureDefense.spectral_signature_scores(class_features)
        top_vectors.append(
            {
                "class_index": int(class_index),
                "class_label": int(class_index),
                "sample_count": int(class_features.shape[0]),
                "feature_dim": int(class_features.shape[1]),
                "vector": np.asarray(right_vectors[0], dtype=np.float32).reshape(-1).tolist(),
                "top_singular_value": float(singular_values[0]) if singular_values.size else 0.0,
                "score_cutoff": float(np.quantile(scores, score_quantile)) if np.size(scores) else 0.0,
                "max_score": float(np.max(scores)) if np.size(scores) else 0.0,
            }
        )

    return layer_index, layer_name, top_vectors


def run_spectral_signature_defense(
    *,
    classifier,
    x_train: np.ndarray,
    y_train_int: np.ndarray,
    is_clean_gt: np.ndarray,  # 1 clean, 0 poison
    params: SpectralParams,
) -> Dict[str, Any]:
    defence = SpectralSignatureDefense(
        classifier=classifier,
        x_train=x_train,
        y_train=y_train_int,
        expected_pp_poison=float(params.expected_pp_poison),
        batch_size=int(params.batch_size),
        eps_multiplier=float(params.eps_multiplier),
    )
    report, is_clean_lst = defence.detect_poison()
    conf_json = defence.evaluate_defence(is_clean=is_clean_gt)
    layer_index, layer_name, top_singular_vectors = _compute_top_singular_vectors(
        classifier=classifier,
        x_train=x_train,
        y_train_int=y_train_int,
        params=params,
    )

    # build scores array
    scores = np.zeros((x_train.shape[0],), dtype=np.float32)
    for k, v in report.items():
        scores[int(k)] = float(v)
    flagged = [i for i, c in enumerate(is_clean_lst) if c == 0]

    return {
        "name": "SpectralSignatureDefense",
        "params": params.__dict__,
        "report": report,
        "is_clean_lst": is_clean_lst,
        "flagged_indices": flagged,
        "scores": scores.tolist(),
        "confusion_matrix_json": conf_json,
        "spectral_feature_layer_index": layer_index,
        "spectral_feature_layer_name": layer_name,
        "top_singular_vectors": top_singular_vectors,
    }