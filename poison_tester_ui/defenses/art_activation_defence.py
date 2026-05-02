from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np
from art.defences.detector.poison.activation_defence import ActivationDefence


@dataclass
class ActivationParams:
    nb_clusters: int = 2
    clustering_method: str = "KMeans"
    nb_dims: int = 10
    reduce: str = "PCA"
    cluster_analysis: str = "smaller"
    ex_re_threshold: float | None = None


def _assign_clean_flags(
    clusters: np.ndarray,
    clean_clusters: np.ndarray,
    poison_clusters: np.ndarray,
) -> np.ndarray:
    assigned_clean = np.empty(np.shape(clusters), dtype=np.int64)
    assigned_clean[np.isin(clusters, clean_clusters)] = 1
    assigned_clean[np.isin(clusters, poison_clusters)] = 0
    return assigned_clean


def _analyze_by_relative_size_safe(
    separated_clusters: List[np.ndarray],
    *,
    nb_clusters: int,
    size_threshold: float = 0.35,
    r_size: int = 2,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    size_threshold = round(float(size_threshold), int(r_size))
    report: Dict[str, Any] = {
        "cluster_analysis": "relative_size",
        "suspicious_clusters": 0,
        "size_threshold": size_threshold,
    }

    all_assigned_clean: List[np.ndarray] = []
    summary_poison_clusters = np.zeros((len(separated_clusters), int(nb_clusters)))

    for class_idx, clusters in enumerate(separated_clusters):
        clusters_arr = np.asarray(clusters, dtype=np.int64).reshape(-1)
        report_class: Dict[str, Any] = {}

        if clusters_arr.size == 0:
            all_assigned_clean.append(np.empty((0,), dtype=np.int64))
            for cluster_id in range(int(nb_clusters)):
                report_class[f"cluster_{cluster_id}"] = {
                    "ptc_data_in_cluster": 0.0,
                    "suspicious_cluster": False,
                }
            report[f"Class_{class_idx}"] = report_class
            continue

        sizes = np.bincount(clusters_arr, minlength=int(nb_clusters))
        if int(np.count_nonzero(sizes)) > 2:
            raise ValueError("RelativeSizeAnalyzer does not support more than two non-empty clusters.")

        total_dp_in_class = int(np.sum(sizes))
        percentages = np.round(sizes / float(total_dp_in_class), int(r_size))
        poison_clusters = np.where(percentages < size_threshold)[0]
        clean_clusters = np.where(percentages >= size_threshold)[0]

        for p_id in poison_clusters:
            summary_poison_clusters[class_idx][int(p_id)] = 1
        for c_id in clean_clusters:
            summary_poison_clusters[class_idx][int(c_id)] = 0

        assigned_clean = _assign_clean_flags(clusters_arr, clean_clusters, poison_clusters)
        all_assigned_clean.append(assigned_clean)

        poison_cluster_ids = set(int(cluster_id) for cluster_id in poison_clusters.tolist())
        for cluster_id in range(int(nb_clusters)):
            ptc = sizes[cluster_id] / float(total_dp_in_class)
            report_class[f"cluster_{cluster_id}"] = {
                "ptc_data_in_cluster": round(float(ptc), 2),
                "suspicious_cluster": int(cluster_id) in poison_cluster_ids,
            }

        report[f"Class_{class_idx}"] = report_class

    report["suspicious_clusters"] = int(np.sum(summary_poison_clusters).item())
    return np.asarray(all_assigned_clean, dtype=object), summary_poison_clusters, report


def _detect_poison_relative_size_safe(
    defence: ActivationDefence,
    *,
    params: ActivationParams,
) -> tuple[Dict[str, Any], List[int]]:
    if not defence.activations_by_class:
        activations = defence._get_activations()
        defence.activations_by_class = defence._segment_by_class(activations, defence.y_train)

    defence.clusters_by_class, defence.red_activations_by_class = defence.cluster_activations(
        nb_clusters=int(params.nb_clusters),
        clustering_method=params.clustering_method,
        nb_dims=int(params.nb_dims),
        reduce=params.reduce,
    )
    assigned_clean_by_class, poisonous_clusters, report = _analyze_by_relative_size_safe(
        defence.clusters_by_class,
        nb_clusters=int(params.nb_clusters),
    )
    defence.assigned_clean_by_class = assigned_clean_by_class
    defence.poisonous_clusters = poisonous_clusters
    report = dict(list(report.items()) + list(defence.get_params().items()))

    n_train = len(defence.x_train)
    indices_by_class = defence._segment_by_class(np.arange(n_train), defence.y_train)
    defence.is_clean_lst = [0] * n_train

    for assigned_clean, indices_dp in zip(defence.assigned_clean_by_class, indices_by_class):
        for assignment, index_dp in zip(assigned_clean, indices_dp):
            if int(assignment) == 1:
                defence.is_clean_lst[int(index_dp)] = 1

    if defence.ex_re_threshold is not None:
        if defence.generator is not None:
            raise RuntimeError("Currently, exclusionary reclassification cannot be used with generators")
        if hasattr(defence.classifier, "clone_for_refitting"):
            report = defence.exclusionary_reclassification(report)

    return report, defence.is_clean_lst


def run_activation_defence(
    *,
    classifier,
    x_train: np.ndarray,
    y_train_int: np.ndarray,
    is_clean_gt: np.ndarray,
    params: ActivationParams,
) -> Dict[str, Any]:
    defence = ActivationDefence(
        classifier=classifier,
        x_train=x_train,
        y_train=y_train_int,
        generator=None,
        ex_re_threshold=params.ex_re_threshold,
    )
    if str(params.cluster_analysis).strip() == "relative-size":
        report, is_clean_lst = _detect_poison_relative_size_safe(defence, params=params)
    else:
        report, is_clean_lst = defence.detect_poison(
            nb_clusters=int(params.nb_clusters),
            clustering_method=params.clustering_method,
            nb_dims=int(params.nb_dims),
            reduce=params.reduce,
            cluster_analysis=params.cluster_analysis,
        )
    conf_json = defence.evaluate_defence(is_clean=is_clean_gt)

    flagged = [i for i, c in enumerate(is_clean_lst) if c == 0]

    # ActivationDefence doesn't return per-index score in a standard way; report is cluster-level.
    return {
        "name": "ActivationDefence",
        "params": params.__dict__,
        "report": report,
        "is_clean_lst": is_clean_lst,
        "flagged_indices": flagged,
        "clusters_by_class": [np.asarray(v).tolist() for v in defence.clusters_by_class],
        "red_activations_by_class": [np.asarray(v).tolist() for v in defence.red_activations_by_class],
        "assigned_clean_by_class": [np.asarray(v).tolist() for v in defence.assigned_clean_by_class],
        "confusion_matrix_json": conf_json,
    }