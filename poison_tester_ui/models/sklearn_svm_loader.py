from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from art.estimators.classification.scikitlearn import ScikitlearnSVC
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from poison_tester_ui.attacks.art_Poison_SVM_attack import SVMClassifierParams


@dataclass
class SKLearnSVCInfo:
    source_type: str
    model_path: Optional[str]
    feature_dim: int
    num_classes: int
    clip_values: Tuple[float, float]
    svm_params: Dict[str, Any]


def _resolve_gamma(value: str | float | int) -> str | float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in {"scale", "auto"}:
        return text
    return float(text)


def _resolve_clip_values(x_train: np.ndarray, clip_values: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    if clip_values is not None:
        return float(clip_values[0]), float(clip_values[1])
    clip_min = float(np.min(x_train))
    clip_max = float(np.max(x_train))
    if clip_min == clip_max:
        clip_max = clip_min + 1.0
    return clip_min, clip_max


def svm_params_from_model(model: SVC) -> SVMClassifierParams:
    params = model.get_params()
    return SVMClassifierParams(
        kernel=str(params.get("kernel", "rbf")),
        C=float(params.get("C", 1.0)),
        degree=int(params.get("degree", 3)),
        gamma=params.get("gamma", "scale"),
        coef0=float(params.get("coef0", 0.0)),
        tol=float(params.get("tol", 1e-3)),
        max_iter=int(params.get("max_iter", -1)),
        random_state=params.get("random_state"),
    )


def _build_art_classifier(
    *,
    svm_params: SVMClassifierParams,
    clip_values: Tuple[float, float],
) -> ScikitlearnSVC:
    model = SVC(
        C=float(svm_params.C),
        kernel=str(svm_params.kernel),
        degree=int(svm_params.degree),
        gamma=_resolve_gamma(svm_params.gamma),
        coef0=float(svm_params.coef0),
        tol=float(svm_params.tol),
        max_iter=int(svm_params.max_iter),
        random_state=svm_params.random_state,
    )
    return ScikitlearnSVC(model=model, clip_values=clip_values)


def _to_one_hot_binary(y: np.ndarray) -> np.ndarray:
    y_int = np.asarray(y, dtype=np.int64).reshape(-1)
    if len(np.unique(y_int)) != 2:
        raise ValueError(f"SVC utility currently supports binary labels only, got classes={np.unique(y_int).tolist()}.")
    return np.eye(2, dtype=np.float32)[y_int]


def train_sklearn_svc_classifier(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    svm_params: SVMClassifierParams,
    clip_values: Optional[Tuple[float, float]] = None,
) -> Tuple[ScikitlearnSVC, SKLearnSVCInfo, SVMClassifierParams]:
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    if x_arr.ndim != 2:
        raise ValueError(f"x_train must be 2D for SVC training, got shape={x_arr.shape}.")
    clip_bounds = _resolve_clip_values(x_arr, clip_values)
    classifier = _build_art_classifier(svm_params=svm_params, clip_values=clip_bounds)
    classifier.fit(x_arr, _to_one_hot_binary(y_arr))
    info = SKLearnSVCInfo(
        source_type="trained_from_dataset",
        model_path=None,
        feature_dim=int(x_arr.shape[1]),
        num_classes=2,
        clip_values=clip_bounds,
        svm_params=asdict(svm_params),
    )
    return classifier, info, svm_params


def load_sklearn_svc_model(
    *,
    model_path: str,
    x_refit: np.ndarray,
    y_refit: np.ndarray,
    clip_values: Optional[Tuple[float, float]] = None,
) -> Tuple[ScikitlearnSVC, SKLearnSVCInfo, SVMClassifierParams]:
    loaded = joblib.load(model_path)
    if isinstance(loaded, ScikitlearnSVC):
        model = loaded.model
    elif isinstance(loaded, SVC):
        model = loaded
    else:
        raise ValueError(f"Unsupported model type in {model_path}: {type(loaded).__name__}. Expected sklearn.svm.SVC or ART ScikitlearnSVC.")

    if not isinstance(model, SVC):
        raise ValueError(f"Loaded model is not sklearn.svm.SVC, got {type(model).__name__}.")

    try:
        check_is_fitted(model)
    except Exception as exc:
        raise ValueError(f"Loaded SVC is not fitted: {exc}") from exc

    svm_params = svm_params_from_model(model)
    classifier, info, _ = train_sklearn_svc_classifier(
        x_train=x_refit,
        y_train=y_refit,
        svm_params=svm_params,
        clip_values=clip_values,
    )
    info.source_type = "loaded_model_refit"
    info.model_path = model_path
    return classifier, info, svm_params