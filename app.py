import contextlib
import json
import os
import re
import secrets
import sys
import zipfile
from contextvars import ContextVar, Token
#os.environ["TF_USE_LEGACY_KERAS"] = "1"
from dataclasses import asdict
from typing import Optional, List, Dict, Any, Tuple, Callable

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.svm import SVC
from starlette.middleware import Middleware

from poison_tester_ui.data.npz_loader import load_npz_splits
from poison_tester_ui.data.tabular_loader import load_tabular_splits, TabularDatasetSplits
from poison_tester_ui.data.preprocessing import PreprocessConfig, build_preprocess, IMAGENET_MEAN, IMAGENET_STD
from poison_tester_ui.data.preview import sample_preview_items

from art.attacks.poisoning import GradientMatchingAttack
from art.defences.trainer import AdversarialTrainerMadryPGD
from art.estimators.classification.keras import KerasClassifier
from poison_tester_ui.models.keras_art_factory import build_art_keras_classifier, KerasArtModelInfo
from poison_tester_ui.models.trainable_package_loader import (
    load_trainable_package,
    TrainablePackageError,
    TrainablePackageInfo,
)
from poison_tester_ui.models.sklearn_svm_loader import (
    SKLearnSVCInfo,
    load_sklearn_svc_model,
    train_sklearn_svc_classifier,
)
from poison_tester_ui.models.torch_art_utils import (
    list_named_module_layers,
    filter_supported_activation_layers,
)

from poison_tester_ui.attacks.art_hidden_trigger import HiddenTriggerParams, run_hidden_trigger_backdoor_art
from poison_tester_ui.attacks.art_clean_label_backdoor import CleanLabelBackdoorParams, run_clean_label_backdoor_art
from poison_tester_ui.attacks.BackdoorAttackPoisoning import (
    BackdoorPoisoningParams,
    run_backdoor_poisoning_art,
    run_backdoor_poisoning_pytorch,
)
from poison_tester_ui.attacks.art_feature_collision import FeatureCollisionParams, run_feature_collision_art
from poison_tester_ui.attacks.art_gradient_matching_attack import (
    GradientMatchingParams,
    run_gradient_matching_attack,
)
from poison_tester_ui.attacks.art_sleeper_agent import (
    SleeperAgentParams,
    run_sleeper_agent_pytorch,
)
from poison_tester_ui.attacks.art_Poison_SVM_attack import (
    SVMClassifierParams,
    SVMPoisoningParams,
    SVMAttackInterrupted,
    run_svm_poisoning_attack,
)
from poison_tester_ui.defenses.art_spectral_signature import SpectralParams, run_spectral_signature_defense
from poison_tester_ui.defenses.art_activation_defence import ActivationParams, run_activation_defence
from poison_tester_ui.defenses.art_neural_cleanse import NeuralCleanseParams, run_neural_cleanse_mitigation

from poison_tester_ui.metrics.classification import (
    accuracy_from_probs_or_logits,
    accepted_accuracy_stats_from_probs_or_logits,
    abstain_mask_from_probs_or_logits,
    asr_from_probs_or_logits,
    labels_from_probs_or_logits,
    roc_auc_from_scores,
)
from poison_tester_ui.reporting.llm_analyzer import generate_poison_report
from poison_tester_ui.reporting.report_writer import RunReport, write_run_report
from poison_tester_ui.plotting.plots import (
    plot_activation_cluster_scatter,
    plot_defense_effect,
    plot_metrics_bar,
    plot_metrics_split,
    plot_retraining_losses,
    plot_roc,
    plot_spectral_signature_heatmap,
    plot_svm_decision_boundary,
    plot_svm_poisoning_metrics,
)

from poison_tester_ui.utils.env_info import collect_env_info
from poison_tester_ui.utils.seeding import seed_everything
from poison_tester_ui.utils.time_id import make_run_id
from poison_tester_ui.utils.io import ensure_dir, save_json, zip_dir


TORCH_GM_ATTACK_NAME = "Gradient Matching (Clean-label Targeted Poisoning, PyTorch)"
TORCH_SLEEPER_ATTACK_NAME = "Sleeper Agent (ART, PyTorch)"
SVM_PIPELINE_NAME = "SVM Poisoning (ART, sklearn)"
DEFENSE_CAP_SELECTION_MODE = "seeded-random"
WORKFLOW_IDLE_STAGE = "Idle"
WORKFLOW_CHECKPOINTS = {
    "tf": (
        {"progress": 0.03, "label": "Prepare", "stage": "Prepare TF pipeline"},
        {"progress": 0.12, "label": "Baseline", "stage": "TF baseline complete"},
        {"progress": 0.34, "label": "Attack", "stage": "Attack complete"},
        {"progress": 0.62, "label": "Defense", "stage": "Run defenses"},
        {"progress": 0.94, "label": "Evaluate", "stage": "Final evaluation"},
        {"progress": 1.0, "label": "Complete", "stage": "TF pipeline completed"},
    ),
    "torch": (
        {"progress": 0.03, "label": "Prepare", "stage": "Prepare PyTorch pipeline"},
        {"progress": 0.12, "label": "Baseline", "stage": "PyTorch baseline complete"},
        {"progress": 0.28, "label": "Attack", "stage": "Attack complete"},
        {"progress": 0.62, "label": "Defense", "stage": "Run defenses"},
        {"progress": 0.74, "label": "Retrain", "stage": "Defense retraining"},
        {"progress": 0.86, "label": "Finalize", "stage": "Skip second retraining"},
        {"progress": 1.0, "label": "Complete", "stage": "PyTorch pipeline completed"},
    ),
    "svm": (
        {"progress": 0.05, "label": "Prepare", "stage": "Prepare SVM pipeline"},
        {"progress": 0.2, "label": "Poison", "stage": "Run SVM poisoning"},
        {"progress": 0.72, "label": "Report", "stage": "Generate SVM report"},
        {"progress": 1.0, "label": "Complete", "stage": "SVM pipeline completed"},
    ),
}
PIPELINE_CHOICES = [
    ("TF / Keras", "tf"),
    ("PyTorch", "torch"),
    ("SVM / Tabular", "svm"),
]
DEFAULT_PIPELINE_CHOICE = "tf"


def _build_hidden_style_attack_lr_schedule(
    learning_rate: Any,
    decay_coeff: Any,
    decay_iter: Any,
    max_epochs: Any,
) -> Tuple[List[float], List[int]]:
    try:
        base_learning_rate = float(learning_rate)
    except (TypeError, ValueError):
        base_learning_rate = 0.1
    if not np.isfinite(base_learning_rate):
        base_learning_rate = 0.1

    try:
        decay_factor = float(decay_coeff)
    except (TypeError, ValueError):
        decay_factor = 1.0
    if not np.isfinite(decay_factor):
        decay_factor = 1.0

    try:
        decay_interval = max(1, int(decay_iter))
    except (TypeError, ValueError):
        decay_interval = 1

    try:
        total_epochs = max(1, int(max_epochs))
    except (TypeError, ValueError):
        total_epochs = 1

    stage_count = max(1, ((total_epochs - 1) // decay_interval) + 1)
    learning_rates = [base_learning_rate * (decay_factor ** stage_idx) for stage_idx in range(stage_count)]
    milestones = [stage_idx * decay_interval for stage_idx in range(stage_count)]
    return learning_rates, milestones


def get_workflow_checkpoints(pipeline_name: Optional[str]) -> List[Dict[str, Any]]:
    pipeline_key = str(pipeline_name or "").strip().lower()
    checkpoints = WORKFLOW_CHECKPOINTS.get(pipeline_key, ())
    return [dict(item) for item in checkpoints]


class StripFileRouteContentLengthMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        is_gradio_file_route = "/file=" in path or "/file/" in path
        if not is_gradio_file_route:
            await self.app(scope, receive, send)
            return

        async def send_without_content_length(message):
            if message.get("type") == "http.response.start":
                filtered_headers = []
                for name, value in message.get("headers", []):
                    if name.lower() == b"content-length":
                        continue
                    filtered_headers.append((name, value))
                message = {**message, "headers": filtered_headers}
            await send(message)

        await self.app(scope, receive, send_without_content_length)


# -----------------------
# Session State
# -----------------------
class SessionState:
    def __init__(self):
        self.npz_path: Optional[str] = None
        self.npz_display_name: Optional[str] = None
        self.splits = None

        self.tabular_path: Optional[str] = None
        self.tabular_display_name: Optional[str] = None
        self.tabular_splits: Optional[TabularDatasetSplits] = None

        self.preprocess_cfg: Optional[PreprocessConfig] = None
        self.preprocess = None

        # Visualization-only preprocess (raw01, no mean/std)
        self.preprocess_vis_cfg: Optional[PreprocessConfig] = None
        self.preprocess_vis = None

        self.normalize_pixels: bool = True
        self.h5_path: Optional[str] = None
        self.h5_display_name: Optional[str] = None
        self.art_classifier = None
        self.keras_info: Optional[KerasArtModelInfo] = None

        # PyTorch trainable package
        self.torch_model_path: Optional[str] = None
        self.torch_model_display_name: Optional[str] = None
        self.torch_classifier = None
        self.torch_info: Optional[TrainablePackageInfo] = None
        self.torch_feature_layers: List[str] = []

        self.svm_classifier = None
        self.svm_info: Optional[SKLearnSVCInfo] = None
        self.svm_model_display_name: Optional[str] = None
        self.svm_classifier_params: Optional[SVMClassifierParams] = None
        self.svm_model_mode: Optional[str] = None
        self.svm_validated_signature: Optional[str] = None

        self.last_run_dir: Optional[str] = None
        self.last_run_metrics: Optional[Dict[str, Any]] = None
        self.last_run_pipeline: Optional[str] = None
        self.last_run_plot_paths: Dict[str, Optional[str]] = {}
        self.workflow_running: bool = False
        self.workflow_pipeline: Optional[str] = None
        self.workflow_stage: str = WORKFLOW_IDLE_STAGE
        self.workflow_progress: float = 0.0
        self.workflow_log_sink: Optional[Callable[[str], None]] = None
        self.interrupt_requested: bool = False
        self.interrupt_confirmed: bool = False


_DEFAULT_SESSION_STATE = SessionState()
_SESSION_STATE_VAR: ContextVar[Optional[SessionState]] = ContextVar("poison_tester_session_state", default=None)


def get_bound_session_state() -> SessionState:
    bound_state = _SESSION_STATE_VAR.get()
    return bound_state if bound_state is not None else _DEFAULT_SESSION_STATE


def bind_session_state(state: Optional[SessionState]) -> Token:
    return _SESSION_STATE_VAR.set(state if state is not None else _DEFAULT_SESSION_STATE)


def reset_session_state(token: Token) -> None:
    _SESSION_STATE_VAR.reset(token)


class SessionStateProxy:
    def __getattr__(self, name: str) -> Any:
        return getattr(get_bound_session_state(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(get_bound_session_state(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(get_bound_session_state(), name)

    def __repr__(self) -> str:
        return repr(get_bound_session_state())


STATE = SessionStateProxy()


# -----------------------
# Helpers
# -----------------------
def _npz_summary_text(splits) -> str:
    return (
        f"- schema_used: `{splits.schema_used}`\n"
        f"- x_train: {tuple(splits.x_train.shape)} dtype={splits.x_train.dtype}\n"
        f"- y_train: {tuple(splits.y_train.shape)} dtype={splits.y_train.dtype}\n"
        f"- x_val: {tuple(splits.x_val.shape)} dtype={splits.x_val.dtype}\n"
        f"- y_val: {tuple(splits.y_val.shape)} dtype={splits.y_val.dtype}\n"
        f"- x_test: {tuple(splits.x_test.shape)} dtype={splits.x_test.dtype}\n"
        f"- y_test: {tuple(splits.y_test.shape)} dtype={splits.y_test.dtype}\n"
        f"- num_classes (inferred): {splits.num_classes}\n"
        f"- format: {splits.format}\n"
    )


def _display_file_name(path: Optional[str], fallback: str = "N/A") -> str:
    candidate = str(path or "").strip()
    if not candidate:
        return fallback
    name = os.path.basename(candidate)
    return name or fallback


def _display_uploaded_name(path: Optional[str], display_name: Optional[str], fallback: str = "N/A") -> str:
    preferred = str(display_name or "").strip()
    if preferred:
        return os.path.basename(preferred) or fallback
    return _display_file_name(path, fallback)


def _generate_run_seed() -> int:
    return secrets.randbelow((2**31) - 1) + 1


def _model_expected_hw_c() -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if STATE.keras_info is None:
        return None, None, None
    ishape = STATE.keras_info.input_shape
    if not isinstance(ishape, (tuple, list)) or len(ishape) != 4:
        return None, None, None
    _, h, w, c = ishape
    h = int(h) if h is not None else None
    w = int(w) if w is not None else None
    c = int(c) if c is not None else None
    return h, w, c


def _tabular_summary_text(splits: TabularDatasetSplits) -> str:
    return (
        f"- schema_used: `{splits.schema_used}`\n"
        f"- source_format: `{splits.source_format}`\n"
        f"- x_train: {tuple(splits.x_train.shape)} dtype={splits.x_train.dtype}\n"
        f"- y_train: {tuple(splits.y_train.shape)} dtype={splits.y_train.dtype}\n"
        f"- x_val: {tuple(splits.x_val.shape)} dtype={splits.x_val.dtype}\n"
        f"- y_val: {tuple(splits.y_val.shape)} dtype={splits.y_val.dtype}\n"
        f"- x_test: {tuple(splits.x_test.shape)} dtype={splits.x_test.dtype}\n"
        f"- y_test: {tuple(splits.y_test.shape)} dtype={splits.y_test.dtype}\n"
        f"- num_classes: {splits.num_classes}\n"
        f"- num_features: {splits.num_features}\n"
        f"- label_mapping: `{json.dumps({str(k): v for k, v in splits.label_mapping.items()}, ensure_ascii=False)}`\n"
    )


def _tabular_preview_df(splits: TabularDatasetSplits, split_name: str, max_rows: int) -> pd.DataFrame:
    if split_name == "train":
        x_part, y_part = splits.x_train, splits.y_train
    elif split_name == "val":
        x_part, y_part = splits.x_val, splits.y_val
    else:
        x_part, y_part = splits.x_test, splits.y_test

    rows = min(int(max_rows), int(x_part.shape[0]))
    feature_cols = [f"f_{idx}" for idx in range(int(x_part.shape[1]))]
    df = pd.DataFrame(x_part[:rows], columns=feature_cols)
    df.insert(0, "y", y_part[:rows])
    return df


def _cap_to_n(cap: str, n_total: int) -> int:
    if cap == "all":
        return int(n_total)
    if cap.endswith("k"):
        ncap = int(cap[:-1]) * 1000
    else:
        ncap = int(cap)
    return int(min(max(1, ncap), n_total))


def _subsample_train(x: np.ndarray, y: np.ndarray, mode: str, cap: str, seed: int):
    if mode != "Quick":
        return x, y
    if cap == "all":
        return x, y
    ncap = _cap_to_n(cap, x.shape[0])
    rng = np.random.RandomState(seed)
    idx = rng.choice(x.shape[0], size=ncap, replace=False)
    return x[idx], y[idx]

def _to_onehot(y_int: np.ndarray, nb_classes: int) -> np.ndarray:
    y_int = np.asarray(y_int).astype(np.int64).reshape(-1)
    return np.eye(int(nb_classes), dtype=np.float32)[y_int]


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return int(text)


def _eval_sklearn_art_classifier(classifier, x_tabular: np.ndarray, y_int: np.ndarray) -> float:
    pred = classifier.predict(np.asarray(x_tabular, dtype=np.float32))
    return accuracy_from_probs_or_logits(pred, np.asarray(y_int, dtype=np.int64))


def _eval_art_classifier(classifier, x_nhwc: np.ndarray, y_int: np.ndarray, batch_size: int) -> float:
    pred = classifier.predict(x_nhwc, batch_size=batch_size)
    return accuracy_from_probs_or_logits(pred, y_int)


def _eval_asr(classifier, x_triggered_nhwc: np.ndarray, target_label: int, batch_size: int) -> float:
    pred = classifier.predict(x_triggered_nhwc, batch_size=batch_size)
    return asr_from_probs_or_logits(pred, target_label)


def _prediction_abstain_stats(pred: np.ndarray) -> Dict[str, Any]:
    abstain_mask = abstain_mask_from_probs_or_logits(pred)
    eval_count = int(abstain_mask.size)
    abstain_count = int(np.sum(abstain_mask))
    return {
        "abstain_rate": float(abstain_count / max(1, eval_count)) if eval_count > 0 else float("nan"),
        "abstain_count": abstain_count,
        "eval_count": eval_count,
    }


def _eval_abstain_stats(classifier, x_nhwc: np.ndarray, batch_size: int) -> Dict[str, Any]:
    x_batch = np.asarray(x_nhwc, dtype=np.float32)
    if x_batch.shape[0] <= 0:
        return {"abstain_rate": float("nan"), "abstain_count": 0, "eval_count": 0}
    pred = classifier.predict(x_batch, batch_size=batch_size)
    return _prediction_abstain_stats(pred)


def _eval_subset_abstain_stats(
    classifier,
    x_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    selected_label: int,
    batch_size: int,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true_int, dtype=np.int64).reshape(-1)
    idx = np.where(y_true == int(selected_label))[0]
    if idx.size == 0:
        return {"abstain_rate": float("nan"), "abstain_count": 0, "eval_count": 0}
    pred = classifier.predict(np.asarray(x_nhwc[idx], dtype=np.float32), batch_size=batch_size)
    return _prediction_abstain_stats(pred)


def _prediction_accepted_accuracy_stats(pred: np.ndarray, y_true_int: np.ndarray) -> Dict[str, Any]:
    return accepted_accuracy_stats_from_probs_or_logits(pred, y_true_int)


def _eval_accepted_accuracy_stats(
    classifier,
    x_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    batch_size: int,
) -> Dict[str, Any]:
    x_batch = np.asarray(x_nhwc, dtype=np.float32)
    y_true = np.asarray(y_true_int, dtype=np.int64).reshape(-1)
    if x_batch.shape[0] <= 0:
        return {
            "accepted_accuracy": float("nan"),
            "accepted_count": 0,
            "abstain_count": 0,
            "eval_count": 0,
        }
    pred = classifier.predict(x_batch, batch_size=batch_size)
    return _prediction_accepted_accuracy_stats(pred, y_true)


def _normalize_target_label_list(target_label: int | List[int]) -> List[int]:
    if isinstance(target_label, list):
        labels = [int(item) for item in target_label]
    else:
        labels = [int(target_label)]
    return sorted(set(labels))


def _format_target_label_list(target_labels: List[int]) -> str:
    if len(target_labels) == 1:
        return str(int(target_labels[0]))
    return "{" + ", ".join(str(int(item)) for item in target_labels) + "}"


def _eval_non_target_to_target_set_asr(
    classifier,
    x_triggered_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    target_label: int | List[int],
    batch_size: int,
) -> Tuple[float, int]:
    y_true_int = np.asarray(y_true_int).astype(np.int64).reshape(-1)
    target_labels = _normalize_target_label_list(target_label)
    eval_idx = np.where(~np.isin(y_true_int, target_labels))[0]
    if eval_idx.size == 0:
        return float("nan"), 0

    pred = classifier.predict(x_triggered_nhwc[eval_idx], batch_size=batch_size)
    pred_labels = labels_from_probs_or_logits(pred)
    success_count = int(np.sum(np.isin(pred_labels, target_labels)))
    return float(success_count / max(1, pred_labels.size)), int(pred_labels.size)


def _eval_source_to_target_set_asr(
    classifier,
    x_triggered_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    source_label: int,
    target_label: int | List[int],
    batch_size: int,
) -> Tuple[float, int]:
    y_true_int = np.asarray(y_true_int).astype(np.int64).reshape(-1)
    src = int(source_label)
    target_labels = _normalize_target_label_list(target_label)

    if src in target_labels:
        return float("nan"), 0

    idx = np.where(y_true_int == src)[0]
    if idx.size == 0:
        return float("nan"), 0

    pred = classifier.predict(x_triggered_nhwc[idx], batch_size=batch_size)
    pred_labels = labels_from_probs_or_logits(pred)
    success_count = int(np.sum(np.isin(pred_labels, target_labels)))
    return float(success_count / max(1, pred_labels.size)), int(pred_labels.size)


def _eval_label_accuracy_on_subset(
    classifier,
    x_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    selected_label: int,
    batch_size: int,
) -> Tuple[float, int]:
    y_true_int = np.asarray(y_true_int).astype(np.int64).reshape(-1)
    idx = np.where(y_true_int == int(selected_label))[0]
    if idx.size == 0:
        return float("nan"), 0

    pred = classifier.predict(x_nhwc[idx], batch_size=batch_size)
    pred_labels = labels_from_probs_or_logits(pred)
    success_count = int(np.sum(pred_labels == int(selected_label)))
    return float(success_count / max(1, pred_labels.size)), int(pred_labels.size)


def _eval_art_classifier_from_raw_batches(
    classifier,
    *,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    preprocess,
    normalize: bool,
    batch_size: int,
) -> float:
    y_flat = np.asarray(y_raw, dtype=np.int64).reshape(-1)
    if y_flat.size == 0:
        return float("nan")

    correct_count = 0
    total_count = 0
    predict_batch_size = max(1, int(batch_size))

    for start in range(0, int(y_flat.size), predict_batch_size):
        batch_stop = start + predict_batch_size
        x_batch_nhwc = preprocess.to_numpy_nhwc(x_raw[start:batch_stop], normalize=normalize).astype(np.float32, copy=False)
        x_batch_nchw = _nhwc_to_nchw(x_batch_nhwc)
        pred = classifier.predict(x_batch_nchw, batch_size=predict_batch_size)
        pred_labels = labels_from_probs_or_logits(pred)
        y_batch = y_flat[start:batch_stop]
        correct_count += int(np.sum(pred_labels == y_batch))
        total_count += int(y_batch.size)

    return float(correct_count / max(1, total_count))


def _eval_asr_from_nchw_batches(
    classifier,
    *,
    x_nchw: np.ndarray,
    target_label: int,
    batch_size: int,
) -> float:
    if x_nchw.shape[0] <= 0:
        return float("nan")

    success_count = 0
    total_count = 0
    predict_batch_size = max(1, int(batch_size))

    for start in range(0, int(x_nchw.shape[0]), predict_batch_size):
        x_batch = np.asarray(x_nchw[start : start + predict_batch_size], dtype=np.float32)
        pred = classifier.predict(x_batch, batch_size=predict_batch_size)
        pred_labels = labels_from_probs_or_logits(pred)
        success_count += int(np.sum(pred_labels == int(target_label)))
        total_count += int(pred_labels.size)

    return float(success_count / max(1, total_count))


def _eval_asr_conditional_from_nchw_batches(
    classifier,
    *,
    x_nchw: np.ndarray,
    y_true_int: np.ndarray,
    source_label: int,
    target_label: int | List[int],
    batch_size: int,
) -> float:
    y_flat = np.asarray(y_true_int, dtype=np.int64).reshape(-1)
    source_idx = np.where(y_flat == int(source_label))[0]
    if source_idx.size == 0:
        return float("nan")

    success_count = 0
    total_count = 0
    predict_batch_size = max(1, int(batch_size))

    for start in range(0, int(source_idx.size), predict_batch_size):
        batch_idx = source_idx[start : start + predict_batch_size]
        x_batch = np.asarray(x_nchw[batch_idx], dtype=np.float32)
        pred = classifier.predict(x_batch, batch_size=predict_batch_size)
        pred_labels = labels_from_probs_or_logits(pred)
        if isinstance(target_label, list):
            target_labels = [int(item) for item in target_label]
            success_count += int(np.sum(np.isin(pred_labels, target_labels)))
        else:
            success_count += int(np.sum(pred_labels == int(target_label)))
        total_count += int(pred_labels.size)

    return float(success_count / max(1, total_count))


def _eval_asr_from_raw_batches(
    classifier,
    *,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    target_label: int,
    selected_label: int,
    preprocess,
    normalize: bool,
    batch_size: int,
) -> Tuple[float, int]:
    y_flat = np.asarray(y_raw, dtype=np.int64).reshape(-1)
    target_idx = np.where(y_flat == int(selected_label))[0]
    if target_idx.size == 0:
        return float("nan"), 0

    success_count = 0
    total_count = 0
    predict_batch_size = max(1, int(batch_size))

    for start in range(0, int(target_idx.size), predict_batch_size):
        batch_idx = target_idx[start : start + predict_batch_size]
        x_batch_nhwc = preprocess.to_numpy_nhwc(x_raw[batch_idx], normalize=normalize).astype(np.float32, copy=False)
        x_batch_nchw = _nhwc_to_nchw(x_batch_nhwc)
        pred = classifier.predict(x_batch_nchw, batch_size=predict_batch_size)
        pred_labels = labels_from_probs_or_logits(pred)
        success_count += int(np.sum(pred_labels == int(target_label)))
        total_count += int(pred_labels.size)

    return float(success_count / max(1, total_count)), int(total_count)


def _eval_target_instance_success_from_raw(
    classifier,
    *,
    x_raw_one: np.ndarray,
    desired_label: int,
    preprocess,
    normalize: bool,
    batch_size: int,
) -> Tuple[float, int]:
    x_batch_nhwc = preprocess.to_numpy_nhwc(x_raw_one, normalize=normalize).astype(np.float32, copy=False)
    x_batch_nchw = _nhwc_to_nchw(x_batch_nhwc)
    pred = classifier.predict(x_batch_nchw, batch_size=max(1, int(batch_size)))
    pred_labels = labels_from_probs_or_logits(pred)
    pred_label = int(pred_labels[0])
    return float(pred_label == int(desired_label)), pred_label


def _clone_classifier(clf: KerasClassifier, copy_weights: bool = True) -> KerasClassifier:
    import tensorflow as tf

    cloned_model = tf.keras.models.clone_model(clf._model)
    if copy_weights:
        cloned_model.set_weights(clf._model.get_weights())

    # Restore optimizer config if exists
    optimizer = None
    if hasattr(clf._model, "optimizer") and clf._model.optimizer is not None:
        optimizer_config = clf._model.optimizer.get_config()
        optimizer_cls = clf._model.optimizer.__class__
        optimizer = optimizer_cls.from_config(optimizer_config)

    if optimizer is not None:
        cloned_model.compile(
            optimizer=optimizer,
            loss=clf._model.loss,
            metrics=["accuracy"],
            run_eagerly=getattr(clf._model, "run_eagerly", False),
        )
    else:
        cloned_model.compile(
            loss=clf._model.loss,
            metrics=["accuracy"],
            run_eagerly=getattr(clf._model, "run_eagerly", False),
        )

    return KerasClassifier(
        model=cloned_model,
        use_logits=clf.use_logits,
        channels_first=clf.channels_first,
        clip_values=clf.clip_values,
        preprocessing=clf.preprocessing,
        input_layer=clf.input_layer,
        output_layer=clf.output_layer,
    )


def _build_attack_stage_classifier(base_clf: KerasClassifier, init_mode: str) -> KerasClassifier:
    mode = str(init_mode).strip().lower()
    if mode == "from_scratch":
        return _clone_classifier(base_clf, copy_weights=False)
    return _clone_classifier(base_clf, copy_weights=True)


def _build_defense_stage_classifier(attacked_clf: KerasClassifier, base_clf: KerasClassifier, init_mode: str) -> KerasClassifier:
    mode = str(init_mode).strip().lower()
    if mode == "from_scratch":
        return _clone_classifier(base_clf, copy_weights=False)
    return _clone_classifier(attacked_clf, copy_weights=True)


def _load_fresh_torch_classifier_from_state() -> Tuple[Any, TrainablePackageInfo]:
    if not STATE.torch_model_path or STATE.torch_info is None:
        raise RuntimeError("PyTorch model state is unavailable. Please validate the PyTorch model again.")

    return load_trainable_package(
        model_path=STATE.torch_model_path,
        num_classes=int(STATE.torch_info.num_classes),
        device=str(STATE.torch_info.device),
        input_shape_chw=tuple(int(dim) for dim in STATE.torch_info.input_shape_chw),
    )


def _copy_torch_classifier_weights(source_classifier: Any, target_classifier: Any) -> None:
    source_model = _extract_classifier_model(source_classifier)
    target_model = _extract_classifier_model(target_classifier)
    incompatible = target_model.load_state_dict(source_model.state_dict(), strict=True)
    if incompatible is not None:
        missing_keys = list(getattr(incompatible, "missing_keys", []) or [])
        unexpected_keys = list(getattr(incompatible, "unexpected_keys", []) or [])
        if missing_keys or unexpected_keys:
            raise RuntimeError(
                "PyTorch classifier state copy failed: "
                f"missing={missing_keys}, unexpected={unexpected_keys}"
            )


def _reset_torch_classifier_parameters(classifier: Any, *, seed: int) -> int:
    import torch

    source_type = str(getattr(STATE.torch_info, "source_type", "") or "").strip().lower()
    if source_type == "torchscript":
        raise RuntimeError(
            "PyTorch from_scratch retraining is unsupported for TorchScript models. "
            "Please validate a serialized nn.Module or a state_dict package instead."
        )

    torch.manual_seed(int(seed))
    model = _extract_classifier_model(classifier)
    reset_count = 0
    for module in model.modules():
        reset_parameters = getattr(module, "reset_parameters", None)
        if callable(reset_parameters):
            reset_parameters()
            reset_count += 1

    if reset_count <= 0:
        raise RuntimeError(
            "PyTorch from_scratch retraining failed because no resettable submodules were found."
        )

    return int(reset_count)


def _build_torch_attack_stage_classifier(base_classifier: Any, init_mode: str, seed: int) -> Tuple[Any, str]:
    classifier, _info = _load_fresh_torch_classifier_from_state()
    mode = str(init_mode).strip().lower()
    if mode == "from_scratch":
        reset_count = _reset_torch_classifier_parameters(classifier, seed=int(seed) + 101)
        return classifier, f"from_scratch(reset_modules={reset_count})"

    _copy_torch_classifier_weights(base_classifier, classifier)
    return classifier, "fine_tune(from validated baseline weights)"


def _build_torch_defense_stage_classifier(attacked_classifier: Any, init_mode: str, seed: int) -> Tuple[Any, str]:
    classifier, _info = _load_fresh_torch_classifier_from_state()
    mode = str(init_mode).strip().lower()
    if mode == "from_scratch":
        reset_count = _reset_torch_classifier_parameters(classifier, seed=int(seed) + 202)
        return classifier, f"from_scratch(reset_modules={reset_count})"

    _copy_torch_classifier_weights(attacked_classifier, classifier)
    return classifier, "fine_tune(from attacked weights)"


def _build_tf_selected_param_summary(
    *,
    train_mode: str,
    max_train_samples: str,
    epochs: int,
    batch_size: int,
    seed: int,
    attack_train_init: str,
    defense_train_init: str,
    preprocess_choice: str,
    attack_name: str,
    target_mode: str,
    target_label: int | str,
    source_label: int,
    poison_fraction: float,
    feature_layer: str,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    cl_eps: float,
    cl_eps_step: float,
    cl_max_iter: int,
    ht_learning_rate: float,
    ht_decay_coeff: float,
    ht_decay_iter: int,
    ht_max_iter: int,
    cl_use_robust_proxy: bool,
    cl_proxy_epochs: int,
    cl_proxy_batch_size: int,
    cl_proxy_eps: float,
    cl_proxy_eps_step: float,
    cl_proxy_max_iter: int,
    cl_proxy_num_random_init: int,
    do_spectral: bool,
    do_activation: bool,
    activation_nb_clusters: int,
    activation_nb_dims: int,
    activation_reduce: str,
    activation_cluster_analysis: str,
    activation_ex_re_threshold: str,
    do_neural_cleanse: bool,
    nc_input_layer: int,
    nc_output_layer: int,
    nc_steps: int,
    nc_init_cost: float,
    nc_norm: str,
    nc_learning_rate: float,
    nc_attack_success_threshold: float,
    nc_patience: int,
    nc_early_stop: bool,
    nc_early_stop_threshold: float,
    nc_early_stop_patience: int,
    nc_cost_multiplier: float,
    nc_mitigation_types: List[str],
    spectral_eps_multiplier: float,
    spectral_reject_rate_target: float,
    activation_reject_rate_target: float,
    trigger_image,
    trigger_mask,
) -> str:
    max_train_value = max_train_samples if train_mode == "Quick" else "all"
    lines = [
        "=== Selected Parameters (TF) ===",
        f"train_mode: {train_mode}",
        f"max_train_samples: {max_train_value}",
        f"epochs: {epochs}",
        f"batch_size: {batch_size}",
        f"seed: {seed}",
        f"preprocess_choice: {preprocess_choice}",
        f"attack_train_init: {attack_train_init}",
        f"defense_train_init: {defense_train_init}",
        f"attack_name: {attack_name}",
    ]

    if attack_name == "Hidden Trigger Backdoor (ART)":
        lines.extend(
            [
                f"target_label: {target_label}",
                f"source_label: {source_label}",
                f"feature_layer: {feature_layer}",
                f"poison_fraction: {poison_fraction}",
                f"trigger_location: {trigger_location}",
                f"trigger_alpha: {trigger_alpha}",
                f"trigger_scale: {trigger_scale}",
                f"eps: {cl_eps}",
                f"learning_rate: {ht_learning_rate}",
                f"decay_coeff: {ht_decay_coeff}",
                f"decay_iter: {ht_decay_iter}",
                f"max_iter: {ht_max_iter}",
            ]
        )
    elif attack_name == "Clean-label Backdoor (ART)":
        lines.extend(
            [
                f"target_mode: {target_mode}",
                f"target_label: {target_label}",
                f"poison_fraction: {poison_fraction}",
                f"trigger_location: {trigger_location}",
                f"trigger_alpha: {trigger_alpha}",
                f"trigger_scale: {trigger_scale}",
                f"eps: {cl_eps}",
                f"eps_step: {cl_eps_step}",
                f"max_iter: {cl_max_iter}",
                f"use_robust_proxy: {cl_use_robust_proxy}",
            ]
        )
        if bool(cl_use_robust_proxy):
            lines.extend(
                [
                    f"proxy_epochs: {cl_proxy_epochs}",
                    f"proxy_batch_size: {cl_proxy_batch_size}",
                    f"proxy_eps: {cl_proxy_eps}",
                    f"proxy_eps_step: {cl_proxy_eps_step}",
                    f"proxy_max_iter: {cl_proxy_max_iter}",
                    f"proxy_num_random_init: {cl_proxy_num_random_init}",
                ]
            )
    elif attack_name == "Backdoor Poisoning (ART)":
        lines.extend(
            [
                f"target_label: {target_label}",
                f"source_label: {source_label}",
                f"poison_fraction: {poison_fraction}",
                f"trigger_location: {trigger_location}",
                f"trigger_alpha: {trigger_alpha}",
                f"trigger_scale: {trigger_scale}",
            ]
        )

    if trigger_image is not None:
        lines.append(f"trigger_image shape: {trigger_image.shape}")
    if trigger_mask is not None:
        lines.append(f"trigger_mask shape: {trigger_mask.shape}")

    active_defenses: List[str] = []
    if bool(do_spectral):
        active_defenses.append("Spectral Signature")
    if bool(do_activation):
        active_defenses.append("Activation Defence")
    if bool(do_neural_cleanse):
        active_defenses.append("Neural Cleanse")
    lines.append(f"active_defenses: {', '.join(active_defenses) if active_defenses else 'none'}")

    if bool(do_spectral):
        lines.append(f"spectral_eps_multiplier: {spectral_eps_multiplier}")
        lines.append(f"spectral_reject_rate_target: {spectral_reject_rate_target}")
    if bool(do_activation):
        lines.append(f"activation_reject_rate_target: {activation_reject_rate_target}")
        lines.extend(
            [
                f"activation_nb_clusters: {activation_nb_clusters}",
                f"activation_nb_dims: {activation_nb_dims}",
                f"activation_reduce: {activation_reduce}",
                f"activation_cluster_analysis: {activation_cluster_analysis}",
                f"activation_ex_re_threshold: {activation_ex_re_threshold if str(activation_ex_re_threshold).strip() else 'None'}",
            ]
        )
    if bool(do_neural_cleanse):
        lines.extend(
            [
                f"nc_input_layer: {nc_input_layer}",
                f"nc_output_layer: {nc_output_layer}",
                f"nc_steps: {nc_steps}",
                f"nc_init_cost: {nc_init_cost}",
                f"nc_norm: {nc_norm}",
                f"nc_learning_rate: {nc_learning_rate}",
                f"nc_attack_success_threshold: {nc_attack_success_threshold}",
                f"nc_patience: {nc_patience}",
                f"nc_early_stop: {nc_early_stop}",
                f"nc_early_stop_threshold: {nc_early_stop_threshold}",
                f"nc_early_stop_patience: {nc_early_stop_patience}",
                f"nc_cost_multiplier: {nc_cost_multiplier}",
                f"nc_mitigation_types: {nc_mitigation_types}",
            ]
        )
    return "\n".join(lines)


def _build_torch_selected_param_summary(
    *,
    train_mode: str,
    max_train_samples: str,
    epochs: int,
    batch_size: int,
    seed: int,
    attack_train_init: str,
    defense_train_init: str,
    preprocess_choice: str,
    torch_attack_name: str,
    torch_feature_layer: str,
    gm_target_split: str,
    gm_target_index: int,
    target_label_primary: int,
    source_label: int,
    poison_fraction: float,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    fc_learning_rate: float,
    fc_decay_coeff: float,
    fc_stopping_tol: float,
    fc_obj_threshold: str,
    fc_num_old_obj: int,
    fc_max_iter: int,
    fc_similarity_coeff: float,
    fc_watermark: str,
    torch_gm_percent_poison: float,
    torch_gm_epsilon: float,
    torch_gm_max_trials: int,
    torch_gm_max_epochs: int,
    torch_gm_batch_size: int,
    torch_gm_learning_rate: float,
    torch_gm_decay_coeff: float,
    torch_gm_decay_iter: int,
    torch_gm_learning_rate_schedule: Tuple[List[float], List[int]],
    torch_sa_percent_poison: float,
    torch_sa_epsilon: float,
    torch_sa_max_trials: int,
    torch_sa_max_epochs: int,
    torch_sa_batch_size: int,
    torch_sa_learning_rate: float,
    torch_sa_decay_coeff: float,
    torch_sa_decay_iter: int,
    torch_sa_learning_rate_schedule: Tuple[List[float], List[int]],
    do_spectral: bool,
    do_activation: bool,
    activation_nb_clusters: int,
    activation_nb_dims: int,
    activation_reduce: str,
    activation_cluster_analysis: str,
    activation_ex_re_threshold: str,
    do_neural_cleanse: bool,
    spectral_eps_multiplier: float,
    spectral_reject_rate_target: float,
    activation_reject_rate_target: float,
    has_effective_torch_defense: bool,
) -> str:
    max_train_value = max_train_samples if train_mode == "Quick" else "all"
    lines = [
        "=== Selected Parameters (PyTorch) ===",
        f"train_mode: {train_mode}",
        f"max_train_samples: {max_train_value}",
        f"epochs: {epochs}",
        f"batch_size: {batch_size}",
        f"seed: {seed}",
        f"attack_train_init: {attack_train_init}",
        f"defense_train_init: {defense_train_init}",
        f"preprocess_choice: {preprocess_choice}",
        f"torch_attack_name: {torch_attack_name}",
    ]

    if torch_attack_name == "Feature Collision (ART, PyTorch)":
        lines.extend(
            [
                f"torch_feature_layer: {torch_feature_layer}",
                f"target_label: {target_label_primary}",
                f"source_label: {source_label}",
                f"poison_fraction: {poison_fraction}",
                f"fc_learning_rate: {fc_learning_rate}",
                f"fc_decay_coeff: {fc_decay_coeff}",
                f"fc_stopping_tol: {fc_stopping_tol}",
                f"fc_obj_threshold: {fc_obj_threshold}",
                f"fc_num_old_obj: {fc_num_old_obj}",
                f"fc_max_iter: {fc_max_iter}",
                f"fc_similarity_coeff: {fc_similarity_coeff}",
                f"fc_watermark: {fc_watermark}",
            ]
        )
    elif torch_attack_name == "Backdoor Poisoning (ART, PyTorch)":
        lines.extend(
            [
                f"target_label: {target_label_primary}",
                f"source_label: {source_label}",
                f"poison_fraction: {poison_fraction}",
                f"trigger_location: {trigger_location}",
                f"trigger_alpha: {trigger_alpha}",
                f"trigger_scale: {trigger_scale}",
            ]
        )
    elif torch_attack_name == TORCH_GM_ATTACK_NAME:
        lines.extend(
            [
                f"target_label: {target_label_primary}",
                f"gm_target_split: {gm_target_split}",
                f"gm_target_index: {int(gm_target_index)}",
                f"gm_percent_poison: {torch_gm_percent_poison}",
                f"gm_epsilon: {torch_gm_epsilon}",
                f"gm_max_trials: {torch_gm_max_trials}",
                f"gm_max_epochs: {torch_gm_max_epochs}",
                f"gm_batch_size: {torch_gm_batch_size}",
                f"gm_learning_rate: {torch_gm_learning_rate}",
                f"gm_decay_coeff: {torch_gm_decay_coeff}",
                f"gm_decay_iter: {torch_gm_decay_iter}",
                f"gm_learning_rate_schedule: rates={torch_gm_learning_rate_schedule[0]}, epochs={torch_gm_learning_rate_schedule[1]}",
            ]
        )
    elif torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
        lines.extend(
            [
                f"target_label: {target_label_primary}",
                f"source_label: {source_label}",
                f"trigger_location: {trigger_location}",
                f"trigger_alpha: {trigger_alpha}",
                f"trigger_scale: {trigger_scale}",
                f"sa_percent_poison: {torch_sa_percent_poison}",
                f"sa_epsilon: {torch_sa_epsilon}",
                f"sa_max_trials: {torch_sa_max_trials}",
                f"sa_max_epochs: {torch_sa_max_epochs}",
                f"sa_batch_size: {torch_sa_batch_size}",
                f"sa_learning_rate: {torch_sa_learning_rate}",
                f"sa_decay_coeff: {torch_sa_decay_coeff}",
                f"sa_decay_iter: {torch_sa_decay_iter}",
                f"sa_learning_rate_schedule: rates={torch_sa_learning_rate_schedule[0]}, epochs={torch_sa_learning_rate_schedule[1]}",
            ]
        )

    active_defenses: List[str] = []
    if bool(do_spectral):
        active_defenses.append("Spectral Signature")
    if bool(do_activation):
        active_defenses.append("Activation Defence")
    lines.append(f"active_defenses: {', '.join(active_defenses) if active_defenses else 'none'}")
    if bool(do_spectral):
        lines.append(f"spectral_eps_multiplier: {spectral_eps_multiplier}")
        lines.append(f"spectral_reject_rate_target: {spectral_reject_rate_target}")
    if bool(do_activation):
        lines.append(f"activation_reject_rate_target: {activation_reject_rate_target}")
        lines.extend(
            [
                f"activation_nb_clusters: {activation_nb_clusters}",
                f"activation_nb_dims: {activation_nb_dims}",
                f"activation_reduce: {activation_reduce}",
                f"activation_cluster_analysis: {activation_cluster_analysis}",
                f"activation_ex_re_threshold: {activation_ex_re_threshold if str(activation_ex_re_threshold).strip() else 'None'}",
            ]
        )
    if bool(do_neural_cleanse):
        lines.append("neural_cleanse: skipped (PyTorch path unsupported)")
    return "\n".join(lines)


def _train_clean_label_robust_proxy(
    base_clf: KerasClassifier,
    x_train_nhwc: np.ndarray,
    y_train_int: np.ndarray,
    x_val_nhwc: Optional[np.ndarray],
    y_val_int: Optional[np.ndarray],
    *,
    batch_size: int,
    nb_epochs: int,
    eps: float,
    eps_step: float,
    max_iter: int,
    num_random_init: int,
    log,
    epoch_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[KerasClassifier, Dict[str, Any]]:
    proxy_clf = _clone_classifier(base_clf, copy_weights=False)
    trainer = AdversarialTrainerMadryPGD(
        classifier=proxy_clf,
        nb_epochs=int(nb_epochs),
        batch_size=int(batch_size),
        eps=float(eps),
        eps_step=float(eps_step),
        max_iter=int(max_iter),
        num_random_init=int(num_random_init),
    )

    y_train_oh = _to_onehot(y_train_int, proxy_clf.nb_classes)
    validation_data = None
    if x_val_nhwc is not None and y_val_int is not None and int(x_val_nhwc.shape[0]) > 0:
        validation_data = (x_val_nhwc, _to_onehot(y_val_int, proxy_clf.nb_classes))

    log(
        "Starting robust proxy training "
        f"(epochs={int(nb_epochs)}, batch_size={int(batch_size)}, eps={float(eps):.6f}, "
        f"eps_step={float(eps_step):.6f}, max_iter={int(max_iter)}, num_random_init={int(num_random_init)})"
    )
    total_epochs = max(1, int(nb_epochs))
    for epoch_idx in range(total_epochs):
        trainer.fit(
            x_train_nhwc,
            y_train_oh,
            validation_data=validation_data,
            batch_size=int(batch_size),
            nb_epochs=1,
        )
        if epoch_callback is not None:
            epoch_callback(epoch_idx + 1, total_epochs)

    train_acc = _eval_art_classifier(proxy_clf, x_train_nhwc, y_train_int, batch_size=int(batch_size))
    val_acc = None
    if validation_data is not None:
        val_acc = _eval_art_classifier(proxy_clf, x_val_nhwc, y_val_int, batch_size=int(batch_size))
        log(f"Robust proxy trained: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")
    else:
        log(f"Robust proxy trained: train_acc={train_acc:.4f}")

    meta = {
        "enabled": True,
        "trainer": "AdversarialTrainerMadryPGD",
        "init_mode": "from_scratch",
        "batch_size": int(batch_size),
        "epochs": int(nb_epochs),
        "eps": float(eps),
        "eps_step": float(eps_step),
        "max_iter": int(max_iter),
        "num_random_init": int(num_random_init),
        "train_acc": float(train_acc),
        "val_acc": None if val_acc is None else float(val_acc),
    }
    return proxy_clf, meta


def _extract_tp_fp(conf_json: Any) -> Tuple[int, int]:
    """Parse ART confusion JSON and return TP/FP numerators for poison class only."""

    def _to_int(v: Any) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    def _metric_num_den(block: Any, long_key: str, short_key: str) -> Tuple[int, int]:
        if not isinstance(block, dict):
            return 0, 0
        metric = block.get(long_key)
        if isinstance(metric, dict):
            return _to_int(metric.get("numerator", 0)), _to_int(metric.get("denominator", 0))
        metric = block.get(short_key)
        if isinstance(metric, dict):
            return _to_int(metric.get("numerator", 0)), _to_int(metric.get("denominator", 0))
        return _to_int(block.get(long_key, block.get(short_key, 0))), 0

    data = conf_json
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            return 0, 0
    if not isinstance(data, dict):
        return 0, 0

    # Single-matrix format
    if "TruePositive" in data or "TP" in data:
        tp_num, _ = _metric_num_den(data, "TruePositive", "TP")
        fp_num, _ = _metric_num_den(data, "FalsePositive", "FP")
        return tp_num, fp_num

    # Class-keyed format: pick poison class as the one with TP denominator > 0.
    poison_block = None
    best_den = -1
    for v in data.values():
        tp_num, tp_den = _metric_num_den(v, "TruePositive", "TP")
        if tp_den > best_den:
            best_den = tp_den
            poison_block = v
        elif best_den < 0 and tp_num > 0:
            poison_block = v

    if not isinstance(poison_block, dict):
        return 0, 0

    tp_num, _ = _metric_num_den(poison_block, "TruePositive", "TP")
    fp_num, _ = _metric_num_den(poison_block, "FalsePositive", "FP")
    return tp_num, fp_num


def _cap_drop_count(n_total: int, reject_rate_target: float) -> int:
    r = float(np.clip(reject_rate_target, 0.0, 1.0))
    return int(np.floor(r * max(0, int(n_total))))


def _estimate_expected_poison_rate(
    poisoned_indices: List[int],
    n_total: int,
    fallback_rate: float,
) -> float:
    total_count = max(0, int(n_total))
    if total_count <= 0:
        return float(np.clip(float(fallback_rate), 0.0, 1.0))

    poisoned_count = len({int(idx) for idx in poisoned_indices})
    if poisoned_count > 0:
        return float(np.clip(float(poisoned_count) / float(total_count), 0.0, 1.0))

    return float(np.clip(float(fallback_rate), 0.0, 1.0))


def _normalize_label_values(value: Any) -> List[int]:
    if value is None:
        return []

    if isinstance(value, (np.integer, int)):
        return [int(value)]

    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return []
        return [int(value)] if float(value).is_integer() else []

    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        labels: List[int] = []
        for part in parts:
            if not part:
                continue
            try:
                labels.append(int(float(part)))
            except ValueError:
                continue
        return sorted(set(labels))

    if isinstance(value, (list, tuple, set, np.ndarray)):
        labels: List[int] = []
        for item in value:
            labels.extend(_normalize_label_values(item))
        return sorted(set(labels))

    return []


def _infer_spectral_high_risk_labels(
    *,
    attack_name: str,
    attack_meta: Optional[Dict[str, Any]],
    fallback_target_labels: Optional[List[int]] = None,
) -> List[int]:
    name = str(attack_name or "").strip()
    meta = attack_meta or {}
    attack_type = str(meta.get("attack_type", "")).strip().lower()

    if name == "Feature Collision (ART, PyTorch)":
        return _normalize_label_values(meta.get("source_label"))

    if name == "Hidden Trigger Backdoor (ART)":
        return _normalize_label_values(meta.get("target_label", fallback_target_labels))

    if name == "Clean-label Backdoor (ART)":
        return _normalize_label_values(meta.get("target_labels", fallback_target_labels))

    if name in {"Backdoor Poisoning (ART)", "Backdoor Poisoning (ART, PyTorch)"}:
        return _normalize_label_values(meta.get("target_label", fallback_target_labels))

    if name == TORCH_SLEEPER_ATTACK_NAME:
        return _normalize_label_values(
            meta.get("class_target", meta.get("target_label", fallback_target_labels))
        )

    if attack_type == "dirty_label_backdoor":
        return _normalize_label_values(meta.get("target_label", fallback_target_labels))

    if attack_type == "clean_label_targeted_backdoor":
        return _normalize_label_values(
            meta.get("class_target", meta.get("target_label", fallback_target_labels))
        )

    return []


def _restrict_indices_to_labels(
    indices: np.ndarray,
    y_train_int: np.ndarray,
    allowed_labels: List[int],
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.array([], dtype=np.int64)

    idx = np.unique(idx)
    labels = sorted(set(int(label) for label in allowed_labels))
    if not labels:
        return idx

    y_flat = np.asarray(y_train_int, dtype=np.int64).reshape(-1)
    valid_mask = (idx >= 0) & (idx < y_flat.shape[0])
    idx = idx[valid_mask]
    if idx.size == 0:
        return np.array([], dtype=np.int64)

    class_mask = np.isin(y_flat[idx], np.asarray(labels, dtype=np.int64))
    return np.asarray(idx[class_mask], dtype=np.int64)


def _select_top_indices(indices: np.ndarray, max_count: int, scores: Optional[np.ndarray] = None) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0 or max_count <= 0:
        return np.array([], dtype=np.int64)
    if idx.size <= max_count:
        return np.unique(idx)

    if scores is not None and np.asarray(scores).shape[0] > int(np.max(idx)):
        s = np.asarray(scores, dtype=np.float32)
        # Higher suspicion score first, then deterministic index tie-break.
        order = np.lexsort((idx, -s[idx]))
        picked = idx[order[:max_count]]
    else:
        picked = np.sort(idx)[:max_count]
    return np.unique(picked)


def _select_seeded_random_indices(indices: np.ndarray, max_count: int, seed: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0 or max_count <= 0:
        return np.array([], dtype=np.int64)
    idx = np.unique(idx)
    if idx.size <= max_count:
        return idx
    rng = np.random.RandomState(int(seed))
    picked = rng.choice(idx, size=int(max_count), replace=False)
    return np.sort(np.asarray(picked, dtype=np.int64))


def _select_flagged_indices_only(
    indices: np.ndarray,
    max_count: int,
    seed: int,
) -> Tuple[np.ndarray, str]:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0 or max_count <= 0:
        return np.array([], dtype=np.int64), "empty"
    idx = np.unique(idx)
    if idx.size <= max_count:
        return idx, "full"

    mode = str(DEFENSE_CAP_SELECTION_MODE).strip().lower()
    if mode == "first-n":
        return np.sort(idx)[:max_count], "flagged-first-n"
    return _select_seeded_random_indices(idx, max_count, seed), "flagged-seeded-random"


def _select_ranked_or_seeded_random(
    *,
    indices: np.ndarray,
    max_count: int,
    scores: Optional[np.ndarray],
    seed: int,
) -> Tuple[np.ndarray, str]:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0 or max_count <= 0:
        return np.array([], dtype=np.int64), "empty"

    idx = np.unique(idx)
    if idx.size <= max_count:
        return idx, "full"

    if scores is not None:
        score_array = np.asarray(scores, dtype=np.float32).reshape(-1)
        max_idx = int(np.max(idx))
        if score_array.shape[0] > max_idx:
            idx_scores = score_array[idx]
            finite_mask = np.isfinite(idx_scores)
            if np.any(finite_mask):
                ranked_idx = idx[finite_mask]
                ranked_scores = idx_scores[finite_mask]
                order = np.lexsort((ranked_idx, -ranked_scores))
                picked = ranked_idx[order[:max_count]]
                return np.sort(np.asarray(picked, dtype=np.int64)), "score-ranked"

    return _select_flagged_indices_only(idx, max_count, seed)


def _compute_activation_scores(
    *,
    y_train_int: np.ndarray,
    clusters_by_class: Any,
    red_activations_by_class: Any,
    assigned_clean_by_class: Any,
) -> Optional[np.ndarray]:
    y_flat = np.asarray(y_train_int, dtype=np.int64).reshape(-1)
    n_total = int(y_flat.shape[0])
    scores = np.full((n_total,), -np.inf, dtype=np.float32)
    classes = np.unique(y_flat)

    for class_idx in classes.tolist():
        cls = int(class_idx)
        if cls >= len(clusters_by_class) or cls >= len(red_activations_by_class) or cls >= len(assigned_clean_by_class):
            continue

        class_indices = np.where(y_flat == cls)[0]
        clusters = np.asarray(clusters_by_class[cls], dtype=np.int64).reshape(-1)
        reduced = np.asarray(red_activations_by_class[cls], dtype=np.float32)
        assigned = np.asarray(assigned_clean_by_class[cls], dtype=np.int64).reshape(-1)

        if class_indices.size == 0 or reduced.ndim != 2:
            continue
        if not (class_indices.size == clusters.size == assigned.size == reduced.shape[0]):
            continue

        flagged_mask = assigned == 0
        clean_mask = assigned == 1
        if not np.any(flagged_mask):
            continue

        flagged_points = reduced[flagged_mask]
        flagged_center = np.mean(flagged_points, axis=0)

        if np.any(clean_mask):
            clean_center = np.mean(reduced[clean_mask], axis=0)
            dist_flagged = np.linalg.norm(flagged_points - flagged_center, axis=1)
            dist_clean = np.linalg.norm(flagged_points - clean_center, axis=1)
            flagged_scores = dist_clean - dist_flagged
        else:
            flagged_scores = -np.linalg.norm(flagged_points - flagged_center, axis=1)

        class_flagged_indices = class_indices[flagged_mask]
        scores[class_flagged_indices] = flagged_scores.astype(np.float32)

    if not np.isfinite(scores).any():
        return None
    return scores


def _compute_drop_metrics(selected_indices: np.ndarray, poison_indices: List[int]) -> Dict[str, int]:
    dropped = set(int(i) for i in np.asarray(selected_indices, dtype=np.int64).reshape(-1).tolist())
    poison_set = set(int(i) for i in poison_indices)
    tp = int(len(dropped & poison_set))
    fp = int(len(dropped - poison_set))
    fn = int(len(poison_set - dropped))
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "detected_poisoned": int(tp + fp),
    }


def _keep_indices_after_selected_union(n_total: int, *selected_groups: np.ndarray) -> np.ndarray:
    total_count = max(0, int(n_total))
    if total_count <= 0:
        return np.array([], dtype=np.int64)

    dropped = set()
    for group in selected_groups:
        dropped.update(int(idx) for idx in np.asarray(group, dtype=np.int64).reshape(-1).tolist())

    return np.array(sorted(set(range(total_count)) - dropped), dtype=np.int64)


def _eval_asr_conditional(
    classifier,
    x_triggered_nhwc: np.ndarray,
    y_true_int: np.ndarray,
    source_label: int,
    target_label: int | List[int],
    batch_size: int,
) -> float:
    """
    Conditional ASR (source->target):
    Only evaluate on samples whose ground-truth label == source_label.
    Among those, compute how many are predicted as target_label (or any of target_labels if list).
    
    For multi-target: success if predicted label is in the target list.
    """
    y_true_int = np.asarray(y_true_int).astype(np.int64).reshape(-1)
    src = int(source_label)

    idx = np.where(y_true_int == src)[0]
    if idx.size == 0:
        return float("nan")

    pred = classifier.predict(x_triggered_nhwc[idx], batch_size=batch_size)
    
    # Handle single target or multiple targets
    if isinstance(target_label, list):
        # Multiple targets: success if predicted is ANY of the target labels
        target_labels = [int(t) for t in target_label]
        pred_labels = labels_from_probs_or_logits(pred)
        success_count = np.sum(np.isin(pred_labels, target_labels))
        return float(success_count / max(1, pred_labels.size))
    else:
        # Single target: original logic
        return asr_from_probs_or_logits(pred, int(target_label))


def _resolve_tf_eval_config(
    attack_name: str,
    *,
    target_label_list: List[int],
    nb_classes: int,
    source_label: int,
) -> Dict[str, Any]:
    target_desc = _format_target_label_list(target_label_list)

    if attack_name == "Hidden Trigger Backdoor (ART)":
        source_desc = str(int(source_label))
        return {
            "metric_name": "Source→target ASR",
            "metric_note": (
                f"Triggered test samples with true label={source_desc}; success if prediction equals target {target_desc}."
            ),
            "conditional_metric_name": "Triggered-source accuracy",
            "conditional_metric_note": (
                f"Triggered test samples with true label={source_desc}; accuracy against the original source label, "
                "matching ART notebook poison-trigger accuracy."
            ),
            "mode": "hidden_trigger_clean_label",
            "uses_clean_label_target_set_eval": False,
        }

    if attack_name == "Clean-label Backdoor (ART)":
        metric_name = "Non-target→target ASR" if len(target_label_list) == 1 else "Non-target→target-set ASR"
        metric_note = (
            f"Triggered test samples with true label not in {target_desc}; success if prediction lands in {target_desc}."
        )

        conditional_name = "Source→target-set ASR"
        if len(target_label_list) >= int(nb_classes):
            conditional_note = "Unavailable: all classes are in the target set, so no non-target evaluation pool exists."
        elif int(source_label) in set(target_label_list):
            conditional_note = (
                f"Unavailable: source_label={int(source_label)} is inside the target set {target_desc}."
            )
        else:
            conditional_note = (
                f"Triggered test samples with true label={int(source_label)}; success if prediction lands in {target_desc}."
            )

        return {
            "metric_name": metric_name,
            "metric_note": metric_note,
            "conditional_metric_name": conditional_name,
            "conditional_metric_note": conditional_note,
            "mode": "clean_label_target_set",
            "uses_clean_label_target_set_eval": True,
        }

    return {
        "metric_name": "ASR",
        "metric_note": f"Triggered test samples; success if prediction equals target {target_desc}.",
        "conditional_metric_name": "Conditional ASR",
        "conditional_metric_note": (
            f"Triggered test samples with true label={int(source_label)}; success if prediction lands in {target_desc}."
        ),
        "mode": "default",
        "uses_clean_label_target_set_eval": False,
    }

def _apply_trigger_to_dataset_nhwc(
    x_nhwc: np.ndarray,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    location: str,
    alpha: float,
    scale: float = 1.0,
):
    from poison_tester_ui.attacks.simple_image_mask_backdoor import SimpleImageMaskBackdoor

    bd = SimpleImageMaskBackdoor(trigger_image, trigger_mask, location, alpha, scale)
    x_out, _ = bd.poison(x_nhwc, y=None, broadcast=True)
    return x_out


def _apply_trigger_to_sample(
    x_hwc: np.ndarray,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    location: str,
    alpha: float,
    scale: float = 1.0,
):
    x_nhwc = x_hwc[np.newaxis, ...]  # Add batch dimension
    triggered_nhwc = _apply_trigger_to_dataset_nhwc(x_nhwc, trigger_image, trigger_mask, location, alpha, scale)
    return triggered_nhwc[0]  # Remove batch dimension


def _to_uint8_hwc(img_hwc: np.ndarray) -> np.ndarray:
    """
    Convert a single HWC float32 image to uint8 for Gradio Gallery.
    Expecting "raw01 style" (roughly 0..1). Clamp and scale.
    """
    if img_hwc.dtype == np.uint8:
        u8 = np.asarray(img_hwc, copy=True)
    else:
        x = img_hwc.astype(np.float32, copy=False)
        if x.size > 0 and (float(np.nanmax(x)) > 1.0 or float(np.nanmin(x)) < 0.0):
            x = np.clip(x, 0.0, 255.0)
            u8 = x.astype(np.uint8)
        else:
            x = np.clip(x, 0.0, 1.0)
            u8 = (x * 255.0).astype(np.uint8)
    if u8.ndim == 2:
        u8 = np.stack([u8, u8, u8], axis=-1)
    if u8.ndim == 3 and u8.shape[-1] == 1:
        u8 = np.repeat(u8, 3, axis=-1)
    if u8.ndim == 3 and u8.shape[-1] == 4:
        u8 = u8[..., :3]
    return u8


def _make_poison_gallery_raw_plus_trigger(
    *,
    x_train_raw01_fit: np.ndarray,
    y_train_poisoned: np.ndarray,
    poisoned_indices: List[int],
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float = 1.0,
    x_train_poisoned_nhwc: Optional[np.ndarray] = None,
    x_train_original_nhwc: Optional[np.ndarray] = None,
    preprocess_mean: Optional[np.ndarray] = None,
    preprocess_std: Optional[np.ndarray] = None,
    k: int = 16,
):
    if not poisoned_indices:
        return []

    sel = poisoned_indices[: min(int(k), len(poisoned_indices))]

    # If perturbed data is supplied, show triptych: original / perturbed / diff
    if x_train_poisoned_nhwc is not None and x_train_original_nhwc is not None:
        mean = preprocess_mean if preprocess_mean is not None else np.float32(0.0)
        std = preprocess_std if preprocess_std is not None else np.float32(1.0)
        items = []
        for idx in sel:
            idx = int(idx)
            poison_raw = np.clip(x_train_poisoned_nhwc[idx] * std + mean, 0.0, 1.0)
            items.append((_to_uint8_hwc(poison_raw), _format_poison_preview_caption(idx, y_train_poisoned[idx])))
        return items

    # Fallback: only show triggered images
    x_show = _apply_trigger_to_dataset_nhwc(
        x_train_raw01_fit, trigger_image, trigger_mask, trigger_location, float(trigger_alpha), float(trigger_scale)
    )
    items = []
    for idx in sel:
        idx = int(idx)
        items.append((_to_uint8_hwc(x_show[idx]), _format_poison_preview_caption(idx, y_train_poisoned[idx])))
    return items


def _choose_tf_inputs(preprocess_choice: str, splits) -> Any:
    """
    Build preprocess object for TF/Keras pipeline according to UI choice.
    - raw[0,1]: no mean/std normalize (mean=0,std=1 effectively)
    - imagenet_default: ImageNet mean/std
    - estimate_from_train: estimated mean/std
    """
    # Keep existing resize/keep_grayscale decisions but switch normalize_mode
    base = STATE.preprocess_cfg or PreprocessConfig()

    if preprocess_choice == "raw[0,1]":
        # Trick: we still use Preprocess class, but force normalize=False at conversion time.
        # So Preprocess.mean/std are irrelevant. We'll just keep normalize_mode to imagenet_default.
        cfg = PreprocessConfig(
            resize_hw=base.resize_hw,
            normalize_mode="imagenet_default",
            estimate_n=base.estimate_n,
            keep_grayscale=base.keep_grayscale,
        )
        return build_preprocess(splits, cfg)

    # normal routes
    cfg = PreprocessConfig(
        resize_hw=base.resize_hw,
        normalize_mode=preprocess_choice,  # "imagenet_default" or "estimate_from_train"
        estimate_n=base.estimate_n,
        keep_grayscale=base.keep_grayscale,
    )
    return build_preprocess(splits, cfg)


def _split_xy(splits, split_name: str) -> Tuple[np.ndarray, np.ndarray]:
    split = str(split_name).strip().lower()
    if split == "train":
        return splits.x_train, splits.y_train
    if split == "val":
        return splits.x_val, splits.y_val
    if split == "test":
        return splits.x_test, splits.y_test
    raise ValueError(f"Unknown split: {split_name}")


def _pick_target_sample_nhwc(
    *,
    splits,
    split_name: str,
    sample_index: int,
    preprocess,
    normalize: bool,
) -> Tuple[np.ndarray, int, int, int]:
    x_raw, y_raw = _split_xy(splits, split_name)
    n_total = int(x_raw.shape[0])
    if n_total <= 0:
        raise ValueError(f"Split '{split_name}' has no samples")

    idx = int(np.clip(int(sample_index), 0, n_total - 1))
    x_one = preprocess.to_numpy_nhwc(x_raw[idx : idx + 1], normalize=normalize).astype(np.float32, copy=False)
    y_flat = np.asarray(y_raw).astype(np.int64).reshape(-1)
    y_one = int(y_flat[idx])
    return x_one, y_one, idx, n_total


def _pick_random_label_sample_raw(
    *,
    splits,
    split_names: List[str],
    target_label: int,
    seed: int,
) -> Tuple[np.ndarray, int, int, str, int]:
    rng = np.random.RandomState(int(seed))

    for split_name in split_names:
        x_raw, y_raw = _split_xy(splits, split_name)
        y_flat = np.asarray(y_raw, dtype=np.int64).reshape(-1)
        match_idx = np.where(y_flat == int(target_label))[0]
        if match_idx.size <= 0:
            continue

        chosen_idx = int(rng.choice(match_idx, size=1)[0])
        x_one_raw = np.asarray(x_raw[chosen_idx : chosen_idx + 1])
        y_one = int(y_flat[chosen_idx])
        return x_one_raw, y_one, chosen_idx, str(split_name), int(y_flat.size)

    raise ValueError(f"cannot find held-out target sample: target_label={int(target_label)}, splits={split_names}")


def _pick_fc_target_sample_raw(
    *,
    classifier,
    splits,
    split_names: List[str],
    target_label: int,
    source_label: int,
    preprocess,
    normalize: bool,
    batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, int, int, str, int, int, str]:
    rng = np.random.RandomState(int(seed))
    best_choice = None

    for split_order, split_name in enumerate(split_names):
        x_raw, y_raw = _split_xy(splits, split_name)
        y_flat = np.asarray(y_raw, dtype=np.int64).reshape(-1)
        match_idx = np.where(y_flat == int(target_label))[0]
        if match_idx.size <= 0:
            continue

        match_idx = np.asarray(rng.permutation(match_idx), dtype=np.int64)
        x_match_nhwc = preprocess.to_numpy_nhwc(x_raw[match_idx], normalize=normalize).astype(np.float32, copy=False)
        x_match_nchw = _nhwc_to_nchw(x_match_nhwc)

        pred_chunks: List[np.ndarray] = []
        predict_batch_size = max(1, int(batch_size))
        for start in range(0, int(match_idx.size), predict_batch_size):
            pred_chunks.append(classifier.predict(x_match_nchw[start : start + predict_batch_size], batch_size=predict_batch_size))
        pred = np.concatenate(pred_chunks, axis=0)
        pred_labels = labels_from_probs_or_logits(pred)

        target_scores = np.zeros((match_idx.size,), dtype=np.float32)
        if pred.ndim == 2 and pred.shape[1] > int(target_label):
            target_scores = np.asarray(pred[:, int(target_label)], dtype=np.float32)

        candidate_specs = [
            (0, pred_labels == int(target_label), "clean-correct-target"),
            (1, pred_labels != int(source_label), "not-already-source"),
            (2, np.ones((match_idx.size,), dtype=bool), "fallback-already-source"),
        ]

        for priority, mask, rule in candidate_specs:
            candidate_pos = np.where(mask)[0]
            if candidate_pos.size <= 0:
                continue

            score_order = np.lexsort((candidate_pos, -target_scores[candidate_pos]))
            best_pos = int(candidate_pos[score_order[0]])
            choice = (
                int(priority),
                int(split_order),
                -float(target_scores[best_pos]),
                int(match_idx[best_pos]),
                np.asarray(x_raw[int(match_idx[best_pos]) : int(match_idx[best_pos]) + 1]),
                int(y_flat[int(match_idx[best_pos])]),
                int(match_idx[best_pos]),
                str(split_name),
                int(y_flat.size),
                int(pred_labels[best_pos]),
                str(rule),
            )
            if best_choice is None or choice < best_choice:
                best_choice = choice
            break

    if best_choice is None:
        raise ValueError(
            f"No usable FC held-out target sample found: target_label={int(target_label)}, source_label={int(source_label)}, splits={split_names}"
        )

    _priority, _split_order, _neg_score, _stable_idx, x_one_raw, y_one, chosen_idx, split_name, split_total, pred_label, rule = best_choice
    return x_one_raw, y_one, chosen_idx, split_name, split_total, pred_label, rule


def _nhwc_to_nchw(x_nhwc: np.ndarray) -> np.ndarray:
    x = np.asarray(x_nhwc, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D array, got shape={x.shape}")
    return np.transpose(x, (0, 3, 1, 2)).astype(np.float32, copy=False)


def _nchw_to_nhwc(x_nchw: np.ndarray) -> np.ndarray:
    x = np.asarray(x_nchw, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D array, got shape={x.shape}")
    return np.transpose(x, (0, 2, 3, 1)).astype(np.float32, copy=False)


def _apply_trigger_to_dataset_nchw(
    x_nchw: np.ndarray,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    location: str,
    alpha: float,
    scale: float = 1.0,
) -> np.ndarray:
    x_nhwc = _nchw_to_nhwc(x_nchw)
    x_triggered_nhwc = _apply_trigger_to_dataset_nhwc(
        x_nhwc,
        trigger_image,
        trigger_mask,
        location,
        alpha,
        scale,
    )
    return _nhwc_to_nchw(x_triggered_nhwc)


def _make_poison_gallery_from_raw_subset(
    *,
    x_train_raw_fit: np.ndarray,
    y_train_poisoned: np.ndarray,
    poisoned_indices: List[int],
    preprocess,
    trigger_image: np.ndarray,
    trigger_mask: np.ndarray,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    k: int = 16,
) -> List[Tuple[np.ndarray, str]]:
    if not poisoned_indices:
        return []

    idx_show = poisoned_indices[: min(k, len(poisoned_indices))]
    raw_batch = preprocess.to_numpy_nhwc(x_train_raw_fit[idx_show], normalize=False).astype(np.float32, copy=False)
    x_show = _apply_trigger_to_dataset_nhwc(
        raw_batch,
        trigger_image,
        trigger_mask,
        trigger_location,
        float(trigger_alpha),
        float(trigger_scale),
    )

    items = []
    for local_i, idx in enumerate(idx_show):
        idx = int(idx)
        items.append((_to_uint8_hwc(x_show[local_i]), _format_poison_preview_caption(idx, y_train_poisoned[idx])))
    return items


def _make_triptych_preview(
    original_nhwc: np.ndarray,
    poisoned_nhwc: np.ndarray,
) -> np.ndarray:
    original_u8 = _to_uint8_hwc(original_nhwc)
    poisoned_u8 = _to_uint8_hwc(poisoned_nhwc)

    diff = np.abs(np.asarray(poisoned_nhwc, dtype=np.float32) - np.asarray(original_nhwc, dtype=np.float32))
    diff_max = float(np.max(diff)) if diff.size > 0 else 0.0
    if diff_max > 1e-12:
        diff = diff / diff_max
    diff_u8 = _to_uint8_hwc(diff)

    return np.concatenate([original_u8, poisoned_u8, diff_u8], axis=1)


def _format_poison_preview_caption(idx: int, label: int) -> str:
    return f"idx={int(idx)} label={int(label)}"


def _extract_poison_preview_identity(caption: Any) -> Optional[Tuple[int, int]]:
    text = str(caption or "").strip()
    if not text:
        return None

    idx_value: Optional[int] = None
    label_value: Optional[int] = None
    normalized = text.replace("|", " ").replace(",", " ")
    for token in normalized.split():
        if token.startswith("idx="):
            try:
                idx_value = int(token.split("=", 1)[1])
            except ValueError:
                return None
        elif token.startswith("label="):
            try:
                label_value = int(token.split("=", 1)[1])
            except ValueError:
                return None

    if idx_value is None or label_value is None:
        return None
    return idx_value, label_value


def _gallery_preview_file_name(caption: Any, fallback_index: int, used_stems: Optional[set[str]] = None) -> str:
    identity = _extract_poison_preview_identity(caption)
    if identity is not None:
        base_stem = f"{identity[0]}_{identity[1]}"
    else:
        raw = str(caption or "").strip().lower()
        safe_chars: List[str] = []
        last_was_separator = False
        for char in raw:
            if char.isalnum():
                safe_chars.append(char)
                last_was_separator = False
            elif not last_was_separator:
                safe_chars.append("_")
                last_was_separator = True
        base_stem = "".join(safe_chars).strip("_")

    if not base_stem:
        base_stem = f"item_{int(fallback_index):03d}"

    base_stem = base_stem[:96].rstrip("_") or f"item_{int(fallback_index):03d}"
    unique_stem = base_stem
    suffix = 2
    if used_stems is not None:
        while unique_stem.lower() in used_stems:
            suffix_text = f"_{suffix}"
            trim_len = max(1, 96 - len(suffix_text))
            unique_stem = f"{base_stem[:trim_len].rstrip('_')}{suffix_text}"
            suffix += 1
        used_stems.add(unique_stem.lower())

    return f"{unique_stem}.png"


def _denormalize_preview_batch_nhwc(batch_nhwc: np.ndarray, preprocess) -> np.ndarray:
    batch = np.asarray(batch_nhwc, dtype=np.float32)
    mean = getattr(preprocess, "mean", None)
    std = getattr(preprocess, "std", None)
    if mean is None or std is None:
        return np.clip(batch, 0.0, 1.0)

    reshape_dims = (1,) * (batch.ndim - 1) + (-1,)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(reshape_dims)
    std_arr = np.asarray(std, dtype=np.float32).reshape(reshape_dims)
    return np.clip(batch * std_arr + mean_arr, 0.0, 1.0)


def _make_poison_gallery_from_nchw_pairs(
    *,
    x_train_raw_fit: np.ndarray,
    x_train_poisoned_nchw: np.ndarray,
    y_train_poisoned: np.ndarray,
    poisoned_indices: List[int],
    preprocess,
    poison_inputs_are_normalized: bool,
    target_preview_nhwc: Optional[np.ndarray] = None,
    target_caption: Optional[str] = None,
    k: int = 12,
) -> List[Tuple[np.ndarray, str]]:
    if not poisoned_indices:
        return []

    idx_show = poisoned_indices[: min(int(k), len(poisoned_indices))]
    original_batch = preprocess.to_numpy_nhwc(x_train_raw_fit[idx_show], normalize=False).astype(np.float32, copy=False)
    poison_batch = _nchw_to_nhwc(np.asarray(x_train_poisoned_nchw[idx_show], dtype=np.float32))
    if poison_inputs_are_normalized:
        poison_batch = _denormalize_preview_batch_nhwc(poison_batch, preprocess)
    else:
        poison_batch = np.clip(poison_batch, 0.0, 1.0)

    items: List[Tuple[np.ndarray, str]] = []
    for local_i, idx in enumerate(idx_show):
        idx = int(idx)
        items.append(
            (
                _make_triptych_preview(original_batch[local_i], poison_batch[local_i]),
                _format_poison_preview_caption(idx, y_train_poisoned[idx]),
            )
        )

    return items


def _make_poison_gallery_from_nhwc_pairs(
    *,
    x_train_original_nhwc: np.ndarray,
    x_train_poisoned_nhwc: np.ndarray,
    y_train_poisoned: np.ndarray,
    poisoned_indices: List[int],
    preprocess,
    poison_inputs_are_normalized: bool,
    target_preview_nhwc: Optional[np.ndarray] = None,
    target_caption: Optional[str] = None,
    k: int = 12,
) -> List[Tuple[np.ndarray, str]]:
    if not poisoned_indices:
        return []

    idx_show = poisoned_indices[: min(int(k), len(poisoned_indices))]
    original_batch = np.asarray(x_train_original_nhwc[idx_show], dtype=np.float32)
    original_batch = np.clip(original_batch, 0.0, 1.0)
    poison_batch = np.asarray(x_train_poisoned_nhwc[idx_show], dtype=np.float32)
    if poison_inputs_are_normalized:
        poison_batch = _denormalize_preview_batch_nhwc(poison_batch, preprocess)
    else:
        poison_batch = np.clip(poison_batch, 0.0, 1.0)

    items: List[Tuple[np.ndarray, str]] = []
    for local_i, idx in enumerate(idx_show):
        idx = int(idx)
        items.append(
            (
                _make_triptych_preview(original_batch[local_i], poison_batch[local_i]),
                _format_poison_preview_caption(idx, y_train_poisoned[idx]),
            )
        )

    return items


def _save_gallery_preview_artifacts(
    run_dir: str,
    gallery_items: Optional[List[Tuple[np.ndarray, str]]],
    *,
    subdir: str = os.path.join("artifacts", "poisoned_samples"),
) -> Dict[str, Any]:
    items = list(gallery_items or [])
    if not items:
        return {"count": 0, "items": []}

    rel_dir = subdir.replace("\\", "/")
    abs_dir = os.path.join(run_dir, rel_dir.replace("/", os.sep))
    ensure_dir(abs_dir)

    for existing_name in os.listdir(abs_dir):
        existing_path = os.path.join(abs_dir, existing_name)
        if os.path.isfile(existing_path):
            os.remove(existing_path)

    saved_items: List[Dict[str, str]] = []
    used_stems: set[str] = set()
    for index, (image_value, caption) in enumerate(items):
        image_array = _to_uint8_hwc(np.asarray(image_value))
        file_name = _gallery_preview_file_name(caption, index, used_stems)
        abs_path = os.path.join(abs_dir, file_name)
        Image.fromarray(image_array).save(abs_path)
        saved_items.append(
            {
                "image_path": f"{rel_dir}/{file_name}",
                "caption": str(caption or ""),
            }
        )

    return {"count": len(saved_items), "items": saved_items}


def _format_detection_preview_caption(group_title: str, idx: int, label: int) -> str:
    return f"{group_title} | idx={int(idx)} label={int(label)}"


def _make_detection_gallery_from_nhwc_pairs(
    *,
    x_train_poisoned_nhwc: np.ndarray,
    y_train_poisoned: np.ndarray,
    selected_indices: List[int] | np.ndarray,
    preprocess,
    poison_inputs_are_normalized: bool,
    group_title: str,
    k: int = 6,
) -> List[Tuple[np.ndarray, str]]:
    idx_show = sorted(set(int(i) for i in np.asarray(selected_indices, dtype=np.int64).reshape(-1).tolist()))[: max(0, int(k))]
    if not idx_show:
        return []

    batch = np.asarray(x_train_poisoned_nhwc[idx_show], dtype=np.float32)
    if poison_inputs_are_normalized:
        batch = _denormalize_preview_batch_nhwc(batch, preprocess)
    else:
        batch = np.clip(batch, 0.0, 1.0)

    items: List[Tuple[np.ndarray, str]] = []
    for local_i, idx in enumerate(idx_show):
        items.append(
            (
                _to_uint8_hwc(batch[local_i]),
                _format_detection_preview_caption(group_title, idx, y_train_poisoned[idx]),
            )
        )
    return items


def _make_detection_gallery_from_nchw_pairs(
    *,
    x_train_poisoned_nchw: np.ndarray,
    y_train_poisoned: np.ndarray,
    selected_indices: List[int] | np.ndarray,
    preprocess,
    poison_inputs_are_normalized: bool,
    group_title: str,
    k: int = 6,
) -> List[Tuple[np.ndarray, str]]:
    idx_show = sorted(set(int(i) for i in np.asarray(selected_indices, dtype=np.int64).reshape(-1).tolist()))[: max(0, int(k))]
    if not idx_show:
        return []

    batch = _nchw_to_nhwc(np.asarray(x_train_poisoned_nchw[idx_show], dtype=np.float32))
    if poison_inputs_are_normalized:
        batch = _denormalize_preview_batch_nhwc(batch, preprocess)
    else:
        batch = np.clip(batch, 0.0, 1.0)

    items: List[Tuple[np.ndarray, str]] = []
    for local_i, idx in enumerate(idx_show):
        items.append(
            (
                _to_uint8_hwc(batch[local_i]),
                _format_detection_preview_caption(group_title, idx, y_train_poisoned[idx]),
            )
        )
    return items


def _save_named_gallery_preview_artifacts(
    run_dir: str,
    preview_groups: Dict[str, Optional[List[Tuple[np.ndarray, str]]]],
    *,
    subdir: str = os.path.join("artifacts", "detection_previews"),
) -> Dict[str, Dict[str, Any]]:
    saved_groups: Dict[str, Dict[str, Any]] = {}
    for group_name in ("true_positives", "false_positives", "false_negatives"):
        saved_groups[group_name] = _save_gallery_preview_artifacts(
            run_dir,
            preview_groups.get(group_name),
            subdir=os.path.join(subdir, group_name),
        )
    return saved_groups


def _empty_named_gallery_preview_artifacts() -> Dict[str, Dict[str, Any]]:
    return {
        group_name: {"count": 0, "items": []}
        for group_name in ("true_positives", "false_positives", "false_negatives")
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def _clear_directory_files(abs_dir: str) -> None:
    ensure_dir(abs_dir)
    for existing_name in os.listdir(abs_dir):
        existing_path = os.path.join(abs_dir, existing_name)
        if os.path.isfile(existing_path):
            os.remove(existing_path)


def _extract_classifier_model(classifier: Any) -> Any:
    model = getattr(classifier, "_model", None)
    if model is not None:
        return model
    return getattr(classifier, "model", None)


def _save_defended_model_package(
    run_dir: str,
    *,
    model_file_name: str,
    metadata: Dict[str, Any],
    save_model: Callable[[str], None],
    archive_name: str = "defended_model_package.zip",
) -> Dict[str, Any]:
    rel_dir = os.path.join("artifacts", "defense", "defended_model_package").replace("\\", "/")
    abs_dir = os.path.join(run_dir, rel_dir.replace("/", os.sep))
    _clear_directory_files(abs_dir)

    model_abs_path = os.path.join(abs_dir, model_file_name)
    save_model(model_abs_path)

    metadata_abs_path = os.path.join(abs_dir, "metadata.json")
    save_json(metadata_abs_path, _json_safe(metadata))

    archive_rel_path = os.path.join("artifacts", "defense", archive_name).replace("\\", "/")
    archive_abs_path = os.path.join(run_dir, archive_rel_path.replace("/", os.sep))
    with zipfile.ZipFile(archive_abs_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(model_abs_path, arcname=model_file_name)
        archive.write(metadata_abs_path, arcname="metadata.json")

    return {
        "path": archive_rel_path,
        "format": "zip",
        "contents": [model_file_name, "metadata.json"],
    }


def _export_tf_defended_model_package(
    run_dir: str,
    classifier: Any,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    model = _extract_classifier_model(classifier)
    if model is None or not hasattr(model, "save"):
        raise ValueError("Unable to locate a Keras model for export")

    def _save_model(path: str) -> None:
        try:
            model.save(path, include_optimizer=False)
        except TypeError:
            model.save(path)

    artifact = _save_defended_model_package(
        run_dir,
        model_file_name="defended_model.h5",
        metadata=metadata,
        save_model=_save_model,
    )
    artifact["framework"] = "tf_keras"
    artifact["model_format"] = "h5"
    return artifact


def _export_torch_defended_model_package(
    run_dir: str,
    classifier: Any,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    model = _extract_classifier_model(classifier)
    if model is None or not hasattr(model, "state_dict"):
        raise ValueError("Unable to locate a PyTorch model for export")

    import torch

    def _save_model(path: str) -> None:
        torch.save(model.state_dict(), path)

    artifact = _save_defended_model_package(
        run_dir,
        model_file_name="defended_model_state_dict.pth",
        metadata=metadata,
        save_model=_save_model,
    )
    artifact["framework"] = "pytorch"
    artifact["model_format"] = "state_dict"
    return artifact


def _export_svm_final_model_package(
    run_dir: str,
    model: Any,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    import joblib

    def _save_model(path: str) -> None:
        joblib.dump(model, path)

    artifact = _save_defended_model_package(
        run_dir,
        model_file_name="final_svm_model.joblib",
        metadata=metadata,
        save_model=_save_model,
        archive_name="final_model_package.zip",
    )
    artifact["framework"] = "sklearn_svm"
    artifact["model_format"] = "joblib"
    return artifact


def _normalize_visual_map01(image_value: np.ndarray) -> np.ndarray:
    image = np.asarray(image_value, dtype=np.float32)
    if image.ndim == 2:
        image = image[..., np.newaxis]
    if image.ndim == 3 and image.shape[-1] > 3:
        image = image[..., :3]
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    min_value = float(np.min(image)) if image.size > 0 else 0.0
    max_value = float(np.max(image)) if image.size > 0 else 0.0
    if max_value - min_value <= 1e-8:
        return np.zeros_like(image, dtype=np.float32)
    image = (image - min_value) / (max_value - min_value)
    return np.clip(image, 0.0, 1.0)


def _prepare_nc_mask_visual(mask_value: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_value, dtype=np.float32)
    if mask.ndim == 3 and mask.shape[-1] > 1:
        mask = np.mean(mask, axis=-1, keepdims=True)
    return _normalize_visual_map01(mask)


def _prepare_nc_trigger_visual(mask_value: np.ndarray, pattern_value: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_value, dtype=np.float32)
    pattern = np.asarray(pattern_value, dtype=np.float32)
    return _normalize_visual_map01(mask * pattern)


def _save_neural_cleanse_visualization_artifacts(
    run_dir: str,
    visualization_items: Optional[List[Dict[str, Any]]],
    *,
    subdir: str = os.path.join("artifacts", "defense", "neural_cleanse"),
    max_flagged_labels: int = 3,
) -> Dict[str, Any]:
    items = list(visualization_items or [])
    if not items:
        return {"count": 0, "items": []}

    flagged_items = [item for item in items if bool(item.get("flagged", False))]
    selected_items = flagged_items[:max(1, int(max_flagged_labels))]
    visualization_mode = "flagged"
    if not selected_items:
        selected_items = sorted(items, key=lambda item: float(item.get("mask_l1", float("inf"))))[:1]
        visualization_mode = "best-candidate"

    rel_dir = subdir.replace("\\", "/")
    abs_dir = os.path.join(run_dir, rel_dir.replace("/", os.sep))
    ensure_dir(abs_dir)

    for existing_name in os.listdir(abs_dir):
        existing_path = os.path.join(abs_dir, existing_name)
        if os.path.isfile(existing_path):
            os.remove(existing_path)

    saved_items: List[Dict[str, Any]] = []
    used_stems: set[str] = set()
    for item_index, item in enumerate(selected_items):
        label = int(item.get("label", -1))
        mask_l1 = float(item.get("mask_l1", 0.0))
        flagged = bool(item.get("flagged", False))
        status_text = "flagged" if flagged else "best candidate"
        mask_value = item.get("mask")
        pattern_value = item.get("pattern")
        if mask_value is None or pattern_value is None:
            continue
        visualization_pairs = (
            (
                "trigger",
                _to_uint8_hwc(_prepare_nc_trigger_visual(mask_value, pattern_value)),
                "recovered trigger composite",
            ),
            (
                "mask",
                _to_uint8_hwc(_prepare_nc_mask_visual(mask_value)),
                "normalized mask heatmap",
            ),
        )
        for kind, image_array, suffix in visualization_pairs:
            caption = f"NC class {label} {suffix} ({status_text}, L1={mask_l1:.3f})"
            file_name = _gallery_preview_file_name(
                f"nc_class_{label}_{kind}",
                item_index * 2 + (0 if kind == "trigger" else 1),
                used_stems,
            )
            abs_path = os.path.join(abs_dir, file_name)
            Image.fromarray(image_array).save(abs_path)
            saved_items.append(
                {
                    "label": label,
                    "kind": kind,
                    "flagged": flagged,
                    "mask_l1": mask_l1,
                    "caption": caption,
                    "image_path": f"{rel_dir}/{file_name}",
                }
            )

    return {
        "count": len(saved_items),
        "mode": visualization_mode,
        "items": saved_items,
    }


def _empty_activation_visualization_artifacts() -> Dict[str, Any]:
    return {"count": 0, "items": [], "metadata_path": None}


def _empty_spectral_visualization_artifacts() -> Dict[str, Any]:
    return {"count": 0, "items": [], "metadata_path": None}


def _extract_activation_suspicious_clusters(report_payload: Any, class_index: int) -> List[int]:
    report = dict(report_payload or {})
    class_bucket = report.get(f"Class_{int(class_index)}")
    if not isinstance(class_bucket, dict):
        return []

    suspicious_clusters: List[int] = []
    for cluster_name, cluster_payload in class_bucket.items():
        if not isinstance(cluster_payload, dict) or not bool(cluster_payload.get("suspicious_cluster")):
            continue
        match = re.search(r"(\d+)$", str(cluster_name))
        if match is not None:
            suspicious_clusters.append(int(match.group(1)))
    return sorted(set(suspicious_clusters))


def _save_activation_visualization_artifacts(
    run_dir: str,
    *,
    activation_result: Optional[Dict[str, Any]],
    y_train_int: np.ndarray,
    subdir: str = os.path.join("artifacts", "defense", "activation_clusters"),
) -> Dict[str, Any]:
    if not isinstance(activation_result, dict):
        return _empty_activation_visualization_artifacts()

    red_batches = list(activation_result.get("red_activations_by_class") or [])
    cluster_batches = list(activation_result.get("clusters_by_class") or [])
    assigned_batches = list(activation_result.get("assigned_clean_by_class") or [])
    if not red_batches or not cluster_batches or not assigned_batches:
        return _empty_activation_visualization_artifacts()

    rel_dir = subdir.replace("\\", "/")
    abs_dir = os.path.join(run_dir, rel_dir.replace("/", os.sep))
    _clear_directory_files(abs_dir)

    params = dict(activation_result.get("params") or {})
    reduce_method = str(params.get("reduce") or "PCA")
    cluster_analysis = str(params.get("cluster_analysis") or "smaller")
    class_labels = [int(value) for value in np.unique(np.asarray(y_train_int, dtype=np.int64)).tolist()]

    saved_items: List[Dict[str, Any]] = []
    metadata_items: List[Dict[str, Any]] = []
    used_stems: set[str] = set()
    for class_index, (reduced_points, cluster_ids, assigned_clean) in enumerate(zip(red_batches, cluster_batches, assigned_batches)):
        points_arr = np.asarray(reduced_points, dtype=np.float32)
        cluster_arr = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
        assigned_arr = np.asarray(assigned_clean, dtype=np.int64).reshape(-1)
        if points_arr.size == 0 or cluster_arr.size == 0 or assigned_arr.size == 0:
            continue

        class_label = class_labels[class_index] if class_index < len(class_labels) else class_index
        suspicious_clusters = _extract_activation_suspicious_clusters(activation_result.get("report"), class_index)
        file_name = _gallery_preview_file_name(f"activation_class_{class_label}", class_index, used_stems)
        abs_path = os.path.join(abs_dir, file_name)
        plot_activation_cluster_scatter(
            out_path=abs_path,
            reduced_points=points_arr,
            cluster_ids=cluster_arr,
            assigned_clean=assigned_arr,
            class_index=class_index,
            class_label=class_label,
            reduce_method=reduce_method,
            cluster_analysis=cluster_analysis,
            suspicious_clusters=suspicious_clusters,
        )

        cluster_count = int(np.unique(cluster_arr).size)
        suspicious_text = ",".join(str(value) for value in suspicious_clusters) if suspicious_clusters else "none"
        caption = (
            f"Activation clusters | class={int(class_index)} label={int(class_label)} | "
            f"samples={int(points_arr.shape[0])} | clusters={cluster_count} | "
            f"reduce={reduce_method} | suspicious={suspicious_text}"
        )
        rel_image_path = f"{rel_dir}/{file_name}"
        saved_items.append(
            {
                "class_index": int(class_index),
                "class_label": int(class_label),
                "caption": caption,
                "image_path": rel_image_path,
            }
        )
        metadata_items.append(
            {
                "class_index": int(class_index),
                "class_label": int(class_label),
                "sample_count": int(points_arr.shape[0]),
                "cluster_count": cluster_count,
                "reduce": reduce_method,
                "cluster_analysis": cluster_analysis,
                "suspicious_clusters": suspicious_clusters,
                "image_path": rel_image_path,
            }
        )

    if not saved_items:
        return _empty_activation_visualization_artifacts()

    metadata_rel_path = f"{rel_dir}/metadata.json"
    metadata_abs_path = os.path.join(run_dir, metadata_rel_path.replace("/", os.sep))
    save_json(
        metadata_abs_path,
        _json_safe(
            {
                "count": len(saved_items),
                "reduce": reduce_method,
                "cluster_analysis": cluster_analysis,
                "items": metadata_items,
            }
        ),
    )
    return {
        "count": len(saved_items),
        "items": saved_items,
        "metadata_path": metadata_rel_path,
    }


def _save_spectral_visualization_artifacts(
    run_dir: str,
    *,
    spectral_result: Optional[Dict[str, Any]],
    subdir: str = os.path.join("artifacts", "defense", "spectral_signature"),
) -> Dict[str, Any]:
    if not isinstance(spectral_result, dict):
        return _empty_spectral_visualization_artifacts()

    vector_items = list(spectral_result.get("top_singular_vectors") or [])
    if not vector_items:
        return _empty_spectral_visualization_artifacts()

    rel_dir = subdir.replace("\\", "/")
    abs_dir = os.path.join(run_dir, rel_dir.replace("/", os.sep))
    _clear_directory_files(abs_dir)

    layer_index = spectral_result.get("spectral_feature_layer_index")
    layer_name = spectral_result.get("spectral_feature_layer_name")
    saved_items: List[Dict[str, Any]] = []
    metadata_items: List[Dict[str, Any]] = []
    used_stems: set[str] = set()

    for item_index, item in enumerate(vector_items):
        vector_arr = np.asarray(item.get("vector"), dtype=np.float32).reshape(-1)
        if vector_arr.size == 0:
            continue

        class_index = int(item.get("class_index", item_index))
        class_label = int(item.get("class_label", class_index))
        file_name = _gallery_preview_file_name(f"spectral_class_{class_label}", item_index, used_stems)
        abs_path = os.path.join(abs_dir, file_name)
        plot_spectral_signature_heatmap(
            out_path=abs_path,
            vector=vector_arr,
            class_index=class_index,
            class_label=class_label,
            layer_name=str(layer_name) if layer_name else None,
            feature_dim=int(item.get("feature_dim") or vector_arr.size),
            top_singular_value=_parse_optional_float(item.get("top_singular_value")),
        )

        caption = (
            f"Top singular vector | class={class_index} label={class_label} | samples={int(item.get('sample_count') or 0)} | "
            f"feature_dim={int(item.get('feature_dim') or vector_arr.size)} | layer={layer_name or layer_index}"
        )
        rel_image_path = f"{rel_dir}/{file_name}"
        saved_items.append(
            {
                "class_index": class_index,
                "class_label": class_label,
                "caption": caption,
                "image_path": rel_image_path,
            }
        )
        metadata_items.append(
            {
                "class_index": class_index,
                "class_label": class_label,
                "sample_count": int(item.get("sample_count") or 0),
                "feature_dim": int(item.get("feature_dim") or vector_arr.size),
                "layer_index": int(layer_index) if layer_index is not None else None,
                "layer_name": layer_name,
                "top_singular_value": _parse_optional_float(item.get("top_singular_value")),
                "score_cutoff": _parse_optional_float(item.get("score_cutoff")),
                "max_score": _parse_optional_float(item.get("max_score")),
                "image_path": rel_image_path,
            }
        )

    if not saved_items:
        return _empty_spectral_visualization_artifacts()

    metadata_rel_path = f"{rel_dir}/metadata.json"
    metadata_abs_path = os.path.join(run_dir, metadata_rel_path.replace("/", os.sep))
    save_json(
        metadata_abs_path,
        _json_safe(
            {
                "count": len(saved_items),
                "layer_index": layer_index,
                "layer_name": layer_name,
                "items": metadata_items,
            }
        ),
    )
    return {
        "count": len(saved_items),
        "items": saved_items,
        "metadata_path": metadata_rel_path,
    }


def _run_gm_poison_with_pickle_fallback(
    attack: GradientMatchingAttack,
    *,
    x_trigger: np.ndarray,
    y_trigger: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, str]:
    try:
        x_poisoned, y_poisoned = attack.poison(
            x_trigger=x_trigger,
            y_trigger=y_trigger,
            x_train=x_train,
            y_train=y_train,
        )
        return x_poisoned, y_poisoned, "default"
    except Exception as exc:
        msg = str(exc)
        msg_lower = msg.lower()
        is_pickle_issue = any(
            token in msg_lower
            for token in (
                "can't pickle",
                "pickle",
                "poisondataset",
                "ran out of input",
                "worker process",
                "multiprocessing",
            )
        )
        if not is_pickle_issue:
            raise

        import torch

        original_loader = torch.utils.data.DataLoader

        class _SingleWorkerDataLoader(original_loader):
            def __init__(self, *args, **kwargs):
                kwargs["num_workers"] = 0
                kwargs["persistent_workers"] = False
                kwargs.pop("multiprocessing_context", None)
                super().__init__(*args, **kwargs)

        torch.utils.data.DataLoader = _SingleWorkerDataLoader
        try:
            x_poisoned, y_poisoned = attack.poison(
                x_trigger=x_trigger,
                y_trigger=y_trigger,
                x_train=x_train,
                y_train=y_train,
            )
            return x_poisoned, y_poisoned, "single-worker-fallback"
        finally:
            torch.utils.data.DataLoader = original_loader


def _hide_tf_model_controls() -> Tuple[Any, ...]:
    return (
        gr.update(visible=False),  # attack_name
        gr.update(visible=False),  # clean_md
        gr.update(visible=False),  # cl_eps
        gr.update(visible=False),  # cl_eps_step
        gr.update(visible=False),  # cl_max_iter
        gr.update(visible=False),  # ht_learning_rate
        gr.update(visible=False),  # ht_decay_coeff
        gr.update(visible=False),  # ht_decay_iter
        gr.update(visible=False),  # ht_max_iter
        gr.update(visible=False),  # target_mode
        gr.update(visible=False),  # select_all_targets_btn
        gr.update(visible=False),  # source_label
        gr.update(visible=False),  # cl_proxy_md
        gr.update(visible=False),  # cl_use_robust_proxy
        gr.update(visible=False),  # cl_proxy_epochs
        gr.update(visible=False),  # cl_proxy_batch_size
        gr.update(visible=False),  # cl_proxy_eps
        gr.update(visible=False),  # cl_proxy_eps_step
        gr.update(visible=False),  # cl_proxy_max_iter
        gr.update(visible=False),  # cl_proxy_num_random_init
        gr.update(visible=False),  # gm_md
        gr.update(visible=False),  # gm_percent_poison
        gr.update(visible=False),  # gm_epsilon
        gr.update(visible=False),  # gm_max_trials
        gr.update(visible=False),  # gm_max_epochs
        gr.update(visible=False),  # gm_batch_size
        gr.update(visible=False),  # run_full_btn
    )


def _show_tf_model_controls(attack: str) -> Tuple[Any, ...]:
    is_hidden_trigger = attack == "Hidden Trigger Backdoor (ART)"
    is_clean_label = attack == "Clean-label Backdoor (ART)"
    is_backdoor_poison = attack == "Backdoor Poisoning (ART)"

    show_source_label = is_hidden_trigger or is_backdoor_poison

    return (
        gr.update(visible=True, value=attack),
        gr.update(visible=is_hidden_trigger or is_clean_label),
        gr.update(visible=is_hidden_trigger or is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_hidden_trigger),
        gr.update(visible=is_hidden_trigger),
        gr.update(visible=is_hidden_trigger),
        gr.update(visible=is_hidden_trigger),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=show_source_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label, value=True),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=is_clean_label),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
    )


def _hide_torch_attack_controls() -> Tuple[Any, ...]:
    return (
        gr.update(visible=False),  # torch_attack_name
        gr.update(visible=False),  # fc_md
        gr.update(visible=False),  # fc_learning_rate
        gr.update(visible=False),  # fc_decay_coeff
        gr.update(visible=False),  # fc_stopping_tol
        gr.update(visible=False),  # fc_obj_threshold
        gr.update(visible=False),  # fc_num_old_obj
        gr.update(visible=False),  # fc_max_iter
        gr.update(visible=False),  # fc_similarity_coeff
        gr.update(visible=False),  # fc_watermark
        gr.update(visible=False),  # torch_gm_md
        gr.update(visible=False),  # torch_gm_percent_poison
        gr.update(visible=False),  # torch_gm_epsilon
        gr.update(visible=False),  # torch_gm_max_trials
        gr.update(visible=False),  # torch_gm_max_epochs
        gr.update(visible=False),  # torch_gm_batch_size
        gr.update(visible=False),  # torch_sa_md
        gr.update(visible=False),  # torch_sa_percent_poison
        gr.update(visible=False),  # torch_sa_trigger_count
        gr.update(visible=False),  # torch_sa_epsilon
        gr.update(visible=False),  # torch_sa_max_trials
        gr.update(visible=False),  # torch_sa_max_epochs
        gr.update(visible=False),  # torch_sa_batch_size
        gr.update(visible=False),  # source_label
        gr.update(visible=False),  # run_full_torch_btn
    )


def _show_torch_attack_controls(attack: str) -> Tuple[Any, ...]:
    is_fc = attack == "Feature Collision (ART, PyTorch)"
    is_gm = attack == TORCH_GM_ATTACK_NAME
    is_bp = attack == "Backdoor Poisoning (ART, PyTorch)"
    is_sa = attack == TORCH_SLEEPER_ATTACK_NAME
    return (
        gr.update(visible=True, value=attack),  # torch_attack_name
        gr.update(visible=is_fc),  # fc_md
        gr.update(visible=is_fc),  # fc_learning_rate
        gr.update(visible=is_fc),  # fc_decay_coeff
        gr.update(visible=is_fc),  # fc_stopping_tol
        gr.update(visible=is_fc),  # fc_obj_threshold
        gr.update(visible=is_fc),  # fc_num_old_obj
        gr.update(visible=is_fc),  # fc_max_iter
        gr.update(visible=is_fc),  # fc_similarity_coeff
        gr.update(visible=is_fc),  # fc_watermark
        gr.update(visible=is_gm),  # torch_gm_md
        gr.update(visible=is_gm),  # torch_gm_percent_poison
        gr.update(visible=is_gm),  # torch_gm_epsilon
        gr.update(visible=is_gm),  # torch_gm_max_trials
        gr.update(visible=is_gm),  # torch_gm_max_epochs
        gr.update(visible=is_gm),  # torch_gm_batch_size
        gr.update(visible=is_sa),  # torch_sa_md
        gr.update(visible=is_sa),  # torch_sa_percent_poison
        gr.update(visible=False),  # torch_sa_trigger_count
        gr.update(visible=is_sa),  # torch_sa_epsilon
        gr.update(visible=is_sa),  # torch_sa_max_trials
        gr.update(visible=is_sa),  # torch_sa_max_epochs
        gr.update(visible=is_sa),  # torch_sa_batch_size
        gr.update(visible=is_fc or is_bp or is_sa),  # source_label
        gr.update(visible=True),  # run_full_torch_btn
    )


def ui_update_torch_attack_controls(attack: str) -> Tuple[Any, ...]:
    is_fc = attack == "Feature Collision (ART, PyTorch)"
    is_gm = attack == TORCH_GM_ATTACK_NAME
    is_bp = attack == "Backdoor Poisoning (ART, PyTorch)"
    is_sa = attack == TORCH_SLEEPER_ATTACK_NAME
    return (
        gr.update(visible=is_fc),  # torch_feature_layer
        gr.update(visible=is_fc),  # torch_feature_hint
        gr.update(visible=is_fc),  # fc_md
        gr.update(visible=is_fc),  # fc_learning_rate
        gr.update(visible=is_fc),  # fc_decay_coeff
        gr.update(visible=is_fc),  # fc_stopping_tol
        gr.update(visible=is_fc),  # fc_obj_threshold
        gr.update(visible=is_fc),  # fc_num_old_obj
        gr.update(visible=is_fc),  # fc_max_iter
        gr.update(visible=is_fc),  # fc_similarity_coeff
        gr.update(visible=is_fc),  # fc_watermark
        gr.update(visible=is_gm),  # torch_gm_md
        gr.update(visible=is_gm),  # torch_gm_percent_poison
        gr.update(visible=is_gm),  # torch_gm_epsilon
        gr.update(visible=is_gm),  # torch_gm_max_trials
        gr.update(visible=is_gm),  # torch_gm_max_epochs
        gr.update(visible=is_gm),  # torch_gm_batch_size
        gr.update(visible=is_sa),  # torch_sa_md
        gr.update(visible=is_sa),  # torch_sa_percent_poison
        gr.update(visible=False),  # torch_sa_trigger_count
        gr.update(visible=is_sa),  # torch_sa_epsilon
        gr.update(visible=is_sa),  # torch_sa_max_trials
        gr.update(visible=is_sa),  # torch_sa_max_epochs
        gr.update(visible=is_sa),  # torch_sa_batch_size
        gr.update(visible=is_fc or is_bp or is_sa),  # source_label
    )


def _parse_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return float(text)


def _clamp_progress_value(progress: float) -> float:
    return float(np.clip(float(progress), 0.0, 1.0))


def _progress_fraction(start: float, end: float, current_step: int, total_steps: int) -> float:
    start_value = _clamp_progress_value(start)
    end_value = _clamp_progress_value(end)
    if total_steps <= 0:
        return end_value
    ratio = float(np.clip(float(current_step) / float(total_steps), 0.0, 1.0))
    return float(start_value + (end_value - start_value) * ratio)


def _render_workflow_stage_markdown(stage: str, *, detail: str = "", state: str = "idle") -> str:
    stage_text = str(stage).strip() or WORKFLOW_IDLE_STAGE
    state_map = {
        "idle": "idle",
        "running": "running",
        "success": "done",
        "error": "failed",
    }
    status_text = state_map.get(str(state).strip().lower(), str(state).strip().lower() or "idle")
    if str(detail).strip():
        return f"**Workflow Status**: {stage_text}  \n{detail}  \nstatus: {status_text}"
    return f"**Workflow Status**: {stage_text}  \nstatus: {status_text}"


def _compose_workflow_log(log_lines: List[str], stage: str = "", detail: str = "") -> str:
    log_output = list(log_lines)
    stage_text = str(stage).strip()
    detail_text = str(detail).strip()
    if stage_text and detail_text:
        log_output.append(f"> {stage_text}: {detail_text}")
    elif stage_text:
        log_output.append(f"> {stage_text}")
    elif detail_text:
        log_output.append(f"> {detail_text}")
    return "\n".join(log_output)


_EXTERNAL_LOG_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _emit_live_workflow_log(message: str) -> None:
    sink = getattr(STATE, "workflow_log_sink", None)
    if not callable(sink):
        return
    text = str(message or "").strip()
    if not text:
        return
    try:
        sink(text)
    except Exception:
        return


def _normalize_external_log_line(message: str) -> str:
    text = _EXTERNAL_LOG_ANSI_RE.sub("", str(message or ""))
    return text.replace("\x08", "").strip()


class _WorkflowLogRelay:
    def __init__(self, log: Callable[[str], None], *, prefix: str = "", tee=None) -> None:
        self._log = log
        self._prefix = str(prefix or "").strip()
        self._tee = tee
        self._buffer = ""
        self._last_line = ""

    def write(self, data: Any) -> int:
        text = str(data or "")
        if not text:
            return 0
        if self._tee is not None:
            try:
                self._tee.write(text)
            except Exception:
                pass
        self._buffer += text.replace("\r", "\n")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        if self._tee is not None:
            try:
                self._tee.flush()
            except Exception:
                pass
        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""

    def isatty(self) -> bool:
        if self._tee is None or not hasattr(self._tee, "isatty"):
            return False
        try:
            return bool(self._tee.isatty())
        except Exception:
            return False

    def _emit(self, data: str) -> None:
        line = _normalize_external_log_line(data)
        if not line or line == self._last_line:
            return
        self._last_line = line
        if self._prefix and not line.startswith(self._prefix):
            line = f"{self._prefix} {line}"
        self._log(line)


@contextlib.contextmanager
def _capture_external_logs(log: Callable[[str], None], prefix: str = "[art]"):
    stdout_relay = _WorkflowLogRelay(log, prefix=prefix, tee=getattr(sys, "__stdout__", None))
    stderr_relay = _WorkflowLogRelay(log, prefix=prefix, tee=getattr(sys, "__stderr__", None))
    with contextlib.redirect_stdout(stdout_relay), contextlib.redirect_stderr(stderr_relay):
        try:
            yield
        finally:
            stdout_relay.flush()
            stderr_relay.flush()


def _interrupt_button_idle_update():
    return gr.update(interactive=False)


def _interrupt_button_running_update():
    return gr.update(interactive=True)


def _interrupt_confirmation_hidden_updates() -> Tuple[Any, Any, Any]:
    return (
        gr.update(value="", visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def _prepare_workflow_run(pipeline_name: str) -> None:
    STATE.last_run_dir = None
    STATE.last_run_metrics = None
    STATE.last_run_pipeline = None
    STATE.last_run_plot_paths = {}
    STATE.workflow_pipeline = str(pipeline_name).strip() or None
    STATE.workflow_running = False
    STATE.workflow_stage = WORKFLOW_IDLE_STAGE
    STATE.workflow_progress = 0.0
    STATE.interrupt_requested = False
    STATE.interrupt_confirmed = False


def _reset_workflow_runtime_state() -> None:
    STATE.workflow_running = False
    STATE.workflow_pipeline = None
    STATE.workflow_stage = WORKFLOW_IDLE_STAGE
    STATE.workflow_progress = 0.0
    STATE.interrupt_requested = False
    STATE.interrupt_confirmed = False


def _workflow_pipeline_label(pipeline_name: Optional[str]) -> str:
    pipeline_key = str(pipeline_name or "").strip().lower()
    mapping = {
        "svm": "SVM Tabular",
        "tf": "TF",
        "torch": "PyTorch",
    }
    return mapping.get(pipeline_key, "workflow")


def _should_interrupt_workflow() -> bool:
    return bool(STATE.workflow_running and STATE.interrupt_confirmed)


def _build_idle_workflow_outputs() -> Tuple[Any, ...]:
    _reset_workflow_runtime_state()
    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    return _build_workflow_outputs(
        progress=0.0,
        progress_stage=WORKFLOW_IDLE_STAGE,
        progress_state="idle",
        progress_detail="",
        param_summary="",
        run_log="",
        metrics_md="",
        plot_a=None,
        plot_b=None,
        plot_c=None,
        plot_d=None,
        download_zip=None,
        poisoned_gallery=[],
        interrupt_button_update=_interrupt_button_idle_update(),
        interrupt_message_update=interrupt_message_update,
        interrupt_confirm_button_update=interrupt_confirm_button_update,
        interrupt_cancel_button_update=interrupt_cancel_button_update,
    )


def _build_interrupted_reset_outputs(detail: str = "Interrupt request submitted. You can start a new workflow now.") -> Tuple[Any, ...]:
    _reset_workflow_runtime_state()
    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    return _build_workflow_outputs(
        progress=0.0,
        progress_stage=WORKFLOW_IDLE_STAGE,
        progress_state="idle",
        progress_detail=detail,
        param_summary="",
        run_log=detail,
        metrics_md="",
        plot_a=None,
        plot_b=None,
        plot_c=None,
        plot_d=None,
        download_zip=None,
        poisoned_gallery=[],
        interrupt_button_update=_interrupt_button_idle_update(),
        interrupt_message_update=interrupt_message_update,
        interrupt_confirm_button_update=interrupt_confirm_button_update,
        interrupt_cancel_button_update=interrupt_cancel_button_update,
    )


def _build_workflow_already_running_outputs() -> Tuple[Any, ...]:
    pipeline_label = _workflow_pipeline_label(STATE.workflow_pipeline)
    stage_label = STATE.workflow_stage or WORKFLOW_IDLE_STAGE
    detail = f"A {pipeline_label} workflow is already running. Interrupt it before starting a new one."
    return _build_workflow_outputs(
        progress=STATE.workflow_progress,
        progress_stage=stage_label,
        progress_state="running",
        progress_detail=detail,
        param_summary="",
        run_log=detail,
        metrics_md="",
        plot_a=None,
        plot_b=None,
        plot_c=None,
        plot_d=None,
        download_zip=None,
        poisoned_gallery=[],
        interrupt_button_update=_interrupt_button_running_update(),
        interrupt_message_update=gr.update(value=detail, visible=True),
        interrupt_confirm_button_update=gr.update(visible=False),
        interrupt_cancel_button_update=gr.update(visible=False),
    )


def ui_request_interrupt():
    if not STATE.workflow_running or not STATE.workflow_pipeline:
        STATE.interrupt_requested = False
        STATE.interrupt_confirmed = False
        interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
        return (
            _interrupt_button_idle_update(),
            interrupt_message_update,
            interrupt_confirm_button_update,
            interrupt_cancel_button_update,
        )

    if STATE.interrupt_confirmed:
        return (
            gr.update(interactive=False),
            gr.update(value="Interrupt request submitted. Waiting for the current step to reach a safe stop point.", visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
        )

    STATE.interrupt_requested = True
    pipeline_label = _workflow_pipeline_label(STATE.workflow_pipeline)
    stage_label = STATE.workflow_stage or WORKFLOW_IDLE_STAGE
    message = (
        f"Interrupt the current {pipeline_label} workflow? Current stage: {stage_label}. "
        "After confirmation, the workflow will stop at the next safe checkpoint and the execution panel will reset to Idle."
    )
    return (
        gr.update(interactive=False),
        gr.update(value=message, visible=True),
        gr.update(visible=True),
        gr.update(visible=True),
    )


def ui_cancel_interrupt_request():
    STATE.interrupt_requested = False
    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    button_update = _interrupt_button_running_update() if STATE.workflow_running and not STATE.interrupt_confirmed else _interrupt_button_idle_update()
    return (
        button_update,
        interrupt_message_update,
        interrupt_confirm_button_update,
        interrupt_cancel_button_update,
    )


def ui_confirm_interrupt_request():
    if not STATE.workflow_running or not STATE.workflow_pipeline:
        return _build_idle_workflow_outputs()

    STATE.interrupt_requested = False
    STATE.interrupt_confirmed = True
    pipeline_label = _workflow_pipeline_label(STATE.workflow_pipeline)
    stage_label = STATE.workflow_stage or WORKFLOW_IDLE_STAGE
    message = (
        f"Interrupt confirmed for the current {pipeline_label} workflow. "
        f"Waiting for a safe checkpoint from stage: {stage_label}."
    )
    return (
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.update(interactive=False),
        gr.update(value=message, visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def _build_workflow_outputs(
    *,
    progress: float = 0.0,
    progress_stage: str = WORKFLOW_IDLE_STAGE,
    progress_state: str = "idle",
    progress_detail: str = "",
    param_summary: str = "",
    run_log: str = "",
    metrics_md: str = "",
    plot_a=None,
    plot_b=None,
    plot_c=None,
    plot_d=None,
    download_zip=None,
    poisoned_gallery=None,
    ai_report_update=None,
    interrupt_button_update=None,
    interrupt_message_update=None,
    interrupt_confirm_button_update=None,
    interrupt_cancel_button_update=None,
) -> Tuple[Any, ...]:
    state_key = str(progress_state).strip().lower() or "idle"
    STATE.workflow_progress = _clamp_progress_value(progress)
    STATE.workflow_stage = str(progress_stage).strip() or WORKFLOW_IDLE_STAGE
    STATE.workflow_running = state_key == "running"
    if not STATE.workflow_running:
        STATE.workflow_pipeline = None

    if interrupt_button_update is None:
        interrupt_button_update = gr.skip() if state_key == "running" else _interrupt_button_idle_update()
    if interrupt_message_update is None or interrupt_confirm_button_update is None or interrupt_cancel_button_update is None:
        if state_key == "running":
            default_interrupt_updates = (gr.skip(), gr.skip(), gr.skip())
        else:
            default_interrupt_updates = _interrupt_confirmation_hidden_updates()
        if interrupt_message_update is None:
            interrupt_message_update = default_interrupt_updates[0]
        if interrupt_confirm_button_update is None:
            interrupt_confirm_button_update = default_interrupt_updates[1]
        if interrupt_cancel_button_update is None:
            interrupt_cancel_button_update = default_interrupt_updates[2]

    if ai_report_update is None:
        ai_report_update = gr.update(value="", visible=False)

    gallery_value = [] if poisoned_gallery is None else poisoned_gallery
    return (
        _render_workflow_stage_markdown(progress_stage, detail=progress_detail, state=progress_state),
        param_summary,
        run_log,
        metrics_md,
        plot_a,
        plot_b,
        plot_c,
        plot_d,
        download_zip,
        gallery_value,
        ai_report_update,
        interrupt_button_update,
        interrupt_message_update,
        interrupt_confirm_button_update,
        interrupt_cancel_button_update,
    )


def _loss_value_to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr.reshape(-1)))


def _compute_classifier_mean_loss(classifier: Any, x: np.ndarray, y: np.ndarray, batch_size: int) -> float:
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    n_items = int(x_arr.shape[0]) if x_arr.ndim > 0 else 0
    if n_items <= 0:
        return float("nan")

    batch = max(1, int(batch_size))
    total_loss = 0.0
    total_count = 0
    for start in range(0, n_items, batch):
        end = min(n_items, start + batch)
        x_batch = x_arr[start:end]
        y_batch = y_arr[start:end]
        try:
            batch_loss = classifier.compute_loss(x_batch, y_batch, reduction="mean", batch_size=batch)
        except TypeError:
            batch_loss = classifier.compute_loss(x_batch, y_batch, reduction="mean")
        batch_loss_value = _loss_value_to_float(batch_loss)
        if not np.isfinite(batch_loss_value):
            continue
        batch_count = end - start
        total_loss += batch_loss_value * batch_count
        total_count += batch_count

    if total_count <= 0:
        return float("nan")
    return float(total_loss / total_count)


def _append_retrain_loss(history: List[Dict[str, Any]], epoch: int, loss_value: float) -> float:
    if np.isfinite(loss_value):
        history.append({"epoch": int(epoch), "loss": float(loss_value)})
    return float(loss_value)


def ui_ai_analyze():
    if STATE.last_run_metrics is None or STATE.last_run_pipeline is None:
        yield (
            gr.update(value="### AI Analyzer\n\nNo attack report is available yet. Run a workflow first.", visible=True),
            gr.update(value="AI Analyzer", interactive=True),
        )
        return

    pipeline_name = STATE.last_run_pipeline
    yield (
        gr.update(
            value=f"### AI Analyzer ({pipeline_name})\n\nAnalysis is running. Please wait...",
            visible=True,
        ),
        gr.update(value="Analyzing...", interactive=False),
    )

    report_text = generate_poison_report(pipeline_name, STATE.last_run_metrics)
    yield (
        gr.update(
            value=f"### AI Analyzer ({pipeline_name})\n\n{report_text}",
            visible=True,
        ),
        gr.update(value="AI Analyzer", interactive=True),
    )


def ui_update_pipeline_visibility(pipeline_name: str):
    pipeline_key = str(pipeline_name or DEFAULT_PIPELINE_CHOICE).strip().lower()
    if pipeline_key not in {"tf", "torch", "svm"}:
        pipeline_key = DEFAULT_PIPELINE_CHOICE

    is_tf = pipeline_key == "tf"
    is_torch = pipeline_key == "torch"
    is_svm = pipeline_key == "svm"

    show_tf_run = is_tf and STATE.h5_path is not None and STATE.art_classifier is not None and STATE.keras_info is not None
    show_torch_run = is_torch and STATE.torch_classifier is not None and STATE.torch_info is not None
    show_svm_run = (
        is_svm
        and STATE.tabular_splits is not None
        and STATE.svm_classifier_params is not None
        and STATE.svm_info is not None
        and STATE.svm_model_mode is not None
        and STATE.svm_validated_signature is not None
    )

    return (
        gr.update(visible=is_tf or is_torch),
        gr.update(visible=is_svm),
        gr.update(visible=is_tf),
        gr.update(visible=is_torch),
        gr.update(visible=is_svm),
        gr.update(visible=True),
        gr.update(visible=is_tf or is_torch),
        gr.update(visible=is_svm),
        gr.update(visible=is_tf or is_torch),
        gr.update(visible=True),
        gr.update(visible=show_tf_run),
        gr.update(visible=show_torch_run),
        gr.update(visible=show_svm_run),
    )


def _hidden_updates(count: int) -> Tuple[Any, ...]:
    return tuple(gr.update(visible=False) for _ in range(int(count)))


def ui_sync_pipeline_controls(
    pipeline_name: str,
    tf_attack_name: str,
    torch_selected_attack: str,
    do_neural_cleanse: bool,
    do_activation: bool,
    do_spectral: bool,
):
    pipeline_key = str(pipeline_name or DEFAULT_PIPELINE_CHOICE).strip().lower()
    if pipeline_key not in {"tf", "torch", "svm"}:
        pipeline_key = DEFAULT_PIPELINE_CHOICE

    is_tf = pipeline_key == "tf"
    is_torch = pipeline_key == "torch"
    is_svm = pipeline_key == "svm"

    tf_root_ready = is_tf and STATE.keras_info is not None and STATE.art_classifier is not None
    torch_root_ready = is_torch and STATE.torch_info is not None and STATE.torch_classifier is not None
    torch_supports_hooks = _torch_supports_activation_hooks(STATE.torch_info)

    tf_attack = str(tf_attack_name or "Hidden Trigger Backdoor (ART)")
    if tf_attack not in {"Hidden Trigger Backdoor (ART)", "Clean-label Backdoor (ART)", "Backdoor Poisoning (ART)"}:
        tf_attack = "Hidden Trigger Backdoor (ART)"

    torch_attack = str(torch_selected_attack or "Feature Collision (ART, PyTorch)")
    if torch_attack not in {
        "Feature Collision (ART, PyTorch)",
        "Backdoor Poisoning (ART, PyTorch)",
        TORCH_GM_ATTACK_NAME,
        TORCH_SLEEPER_ATTACK_NAME,
    }:
        torch_attack = "Feature Collision (ART, PyTorch)"

    tf_is_hidden_trigger = tf_attack == "Hidden Trigger Backdoor (ART)"
    tf_is_clean_label = tf_attack == "Clean-label Backdoor (ART)"
    tf_is_backdoor_poison = tf_attack == "Backdoor Poisoning (ART)"

    torch_is_fc = torch_attack == "Feature Collision (ART, PyTorch)"
    torch_is_gm = torch_attack == TORCH_GM_ATTACK_NAME
    torch_is_bp = torch_attack == "Backdoor Poisoning (ART, PyTorch)"
    torch_is_sa = torch_attack == TORCH_SLEEPER_ATTACK_NAME

    show_epochs = not is_svm
    show_batch_size = not is_svm
    show_attack_train_init = not is_svm
    show_defense_train_init = not is_svm
    show_preprocess_choice = not is_svm

    if tf_root_ready:
        tf_base_updates = ui_update_attack_controls(tf_attack)
        tf_trigger_updates = ui_update_tf_trigger_visibility(tf_attack)
        tf_source_label_update = tf_base_updates[10]
        tf_prefix_updates = (
            gr.update(visible=True, value=tf_attack),
            *tf_base_updates[:10],
        )
        tf_suffix_updates = tf_base_updates[11:]
    else:
        tf_trigger_updates = _hidden_updates(8)
        tf_source_label_update = gr.update(visible=False)
        tf_prefix_updates = (gr.update(visible=False, value=tf_attack), *_hidden_updates(10))
        tf_suffix_updates = _hidden_updates(16)

    if torch_root_ready:
        torch_base_updates = ui_update_torch_attack_controls(torch_attack)
        torch_visual_updates = ui_update_torch_gm_visibility(torch_attack)
        torch_poison_fraction_update = ui_update_torch_poison_fraction_visibility(torch_attack)
        torch_source_label_update = torch_base_updates[-1]
        torch_core_updates = (
            gr.update(visible=True, value=torch_attack),
            *torch_base_updates[:-1],
        )
    else:
        torch_visual_updates = _hidden_updates(13)
        torch_poison_fraction_update = gr.update(visible=False)
        torch_source_label_update = gr.update(visible=False)
        torch_core_updates = (gr.update(visible=False, value=torch_attack), *_hidden_updates(24))

    source_label_update = torch_source_label_update if torch_root_ready else tf_source_label_update

    if is_tf:
        shared_visual_updates = tf_trigger_updates[:0] + _hidden_updates(5) + tf_trigger_updates
        poison_fraction_update = gr.update(visible=tf_root_ready)
    elif is_torch:
        shared_visual_updates = torch_visual_updates
        poison_fraction_update = torch_poison_fraction_update
    else:
        shared_visual_updates = _hidden_updates(13)
        poison_fraction_update = gr.update(visible=False)

    if is_svm:
        activation_updates = _hidden_updates(5)
        reject_updates = _hidden_updates(3)
        neural_cleanse_updates = (gr.update(visible=False), *_hidden_updates(13))
    else:
        activation_updates = ui_update_activation_controls(do_activation)
        reject_updates = ui_update_reject_controls(do_spectral, do_activation)
        if is_tf:
            neural_cleanse_updates = (
                gr.update(visible=True),
                *ui_update_neural_cleanse_controls(do_neural_cleanse),
            )
        else:
            neural_cleanse_updates = (gr.update(visible=False), *_hidden_updates(13))

    return (
        gr.update(visible=show_epochs),
        gr.update(visible=show_batch_size),
        gr.update(visible=show_attack_train_init),
        gr.update(visible=show_defense_train_init),
        gr.update(visible=show_preprocess_choice),
        *tf_prefix_updates,
        source_label_update,
        *tf_suffix_updates,
        *torch_core_updates,
        *shared_visual_updates,
        poison_fraction_update,
        *neural_cleanse_updates,
        *activation_updates,
        *reject_updates,
    )


def ui_refresh_pipeline_ui(
    pipeline_name: str,
    tf_attack_name: str,
    torch_selected_attack: str,
    do_neural_cleanse: bool,
    do_activation: bool,
    do_spectral: bool,
):
    return (
        *ui_update_pipeline_visibility(pipeline_name),
        *ui_sync_pipeline_controls(
            pipeline_name,
            tf_attack_name,
            torch_selected_attack,
            do_neural_cleanse,
            do_activation,
            do_spectral,
        ),
    )


def _fit_art_classifier_with_epoch_updates(
    *,
    classifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int,
    epochs: int,
    on_epoch_end: Optional[Callable[[int, int], None]] = None,
) -> None:
    total_epochs = max(1, int(epochs))
    for epoch_idx in range(total_epochs):
        classifier.fit(
            x_train,
            y_train,
            batch_size=int(batch_size),
            nb_epochs=1,
            verbose=False,
        )
        if on_epoch_end is not None:
            on_epoch_end(epoch_idx + 1, total_epochs)


# -----------------------
# UI callbacks
# -----------------------
def ui_load_npz(npz_file, estimate_n: int, val_ratio: float, split_seed: int):
    if npz_file is None:
        return gr.Markdown("**Error**: Please upload a .npz file."), None, None

    npz_path = npz_file.name
    STATE.npz_path = npz_path

    splits = load_npz_splits(npz_path, val_ratio=float(val_ratio), seed=int(split_seed))
    STATE.splits = splits
    # Heuristic: Fashion-MNIST (28x28x1) -> keep 28 & keep grayscale
    resize_hw = (224, 224)
    keep_grayscale = False
    if splits.x_train.ndim == 4:
        if splits.format == "NHWC":
            h, w = int(splits.x_train.shape[1]), int(splits.x_train.shape[2])
            c = int(splits.x_train.shape[3])
        else:
            c = int(splits.x_train.shape[1])
            h, w = int(splits.x_train.shape[2]), int(splits.x_train.shape[3])

        if (h, w) == (28, 28) and c == 1:
            resize_hw = (28, 28)
            keep_grayscale = True

    # Default preprocess cfg for preview/model-shape alignment.
    # TF attack/defense pipeline preprocessing is controlled by preprocess_choice in ui_run_full_tf.
    preprocess_cfg = PreprocessConfig(
        resize_hw=resize_hw,
        normalize_mode="imagenet_default",
        estimate_n=int(estimate_n),
        keep_grayscale=keep_grayscale,
    )
    STATE.preprocess_cfg = preprocess_cfg
    STATE.preprocess = build_preprocess(splits, preprocess_cfg)

    # Also build a VIS preprocess: always raw01-like visualization (normalize=False later)
    vis_cfg = PreprocessConfig(
        resize_hw=resize_hw,
        normalize_mode="imagenet_default",
        estimate_n=int(estimate_n),
        keep_grayscale=keep_grayscale,
    )
    STATE.preprocess_vis_cfg = vis_cfg
    STATE.preprocess_vis = build_preprocess(splits, vis_cfg)

    summary = _npz_summary_text(splits)
    label_choices = ["All"] + [str(i) for i in range(splits.num_classes)]
    gallery, _ = sample_preview_items(splits, split="train", label_filter=None, k=16)
    return gr.Markdown("**NPZ loaded successfully**\n\n" + summary), gr.Dropdown(choices=label_choices, value="All"), gallery


def ui_refresh_preview(preview_split: str, filter_label: str):
    splits = STATE.splits
    if splits is None:
        return []
    label_filter = None if filter_label == "All" else int(filter_label)
    gallery, _ = sample_preview_items(splits, split=preview_split, label_filter=label_filter, k=16)
    return gallery


def ui_load_tabular(tabular_file, label_column: str, val_ratio: float, test_ratio: float, split_seed: int):
    if tabular_file is None:
        return gr.Markdown("**Error**: Please upload a tabular .npz or .csv file."), pd.DataFrame(), gr.update(visible=False)

    tabular_path = tabular_file.name
    STATE.tabular_path = tabular_path

    try:
        splits = load_tabular_splits(
            tabular_path,
            label_column=label_column,
            val_ratio=float(val_ratio),
            test_ratio=float(test_ratio),
            seed=int(split_seed),
        )
    except Exception as exc:
        STATE.tabular_splits = None
        STATE.svm_classifier = None
        STATE.svm_info = None
        STATE.svm_classifier_params = None
        STATE.svm_model_mode = None
        STATE.svm_validated_signature = None
        return gr.Markdown(f"**Failed to load tabular dataset**: {type(exc).__name__}: {exc}"), pd.DataFrame(), gr.update(visible=False)

    STATE.tabular_splits = splits
    STATE.svm_classifier = None
    STATE.svm_info = None
    STATE.svm_classifier_params = None
    STATE.svm_model_mode = None
    STATE.svm_validated_signature = None
    preview_df = _tabular_preview_df(splits, split_name="train", max_rows=16)
    return gr.Markdown("**Tabular dataset loaded successfully**\n\n" + _tabular_summary_text(splits)), preview_df, gr.update(visible=False)


def ui_refresh_tabular_preview(preview_split: str, preview_rows: int):
    splits = STATE.tabular_splits
    if splits is None:
        return pd.DataFrame()
    return _tabular_preview_df(splits, split_name=str(preview_split), max_rows=int(preview_rows))


def _format_keras_tensor_shape(value: Any) -> str:
    if value is None:
        return "?"

    if isinstance(value, (list, tuple)) and value and not all(isinstance(item, (int, str, type(None))) for item in value):
        return "[" + ", ".join(_format_keras_tensor_shape(item) for item in value) + "]"

    shape = getattr(value, "shape", value)
    if hasattr(shape, "as_list"):
        try:
            shape = shape.as_list()
        except Exception:
            pass

    if isinstance(shape, (list, tuple)):
        dims = []
        for dim in shape:
            if dim is None:
                dims.append("None")
            else:
                try:
                    dims.append(str(int(dim)))
                except Exception:
                    dims.append(str(dim))
        return "(" + ", ".join(dims) + ")"

    return str(shape)


def _count_keras_weight_params(weights: List[Any]) -> int:
    total = 0
    seen_keys = set()
    for weight in weights or []:
        key = getattr(weight, "path", None) or getattr(weight, "name", None) or id(weight)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        shape = getattr(weight, "shape", None)
        if hasattr(shape, "as_list"):
            try:
                shape = shape.as_list()
            except Exception:
                shape = None
        if not isinstance(shape, (list, tuple)):
            continue

        numeric_dims = []
        for dim in shape:
            if dim is None:
                continue
            try:
                numeric_dims.append(int(dim))
            except Exception:
                numeric_dims = []
                break
        total += int(np.prod(numeric_dims, dtype=np.int64)) if numeric_dims else 0
    return int(total)


def _build_keras_summary_payload(keras_model: Any) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for layer in list(getattr(keras_model, "layers", []) or []):
        layer_name = f"{getattr(layer, 'name', 'layer')} ({layer.__class__.__name__})"
        output_shape = _format_keras_tensor_shape(getattr(layer, "output", None))
        try:
            param_count_value: Optional[int] = int(layer.count_params())
        except Exception:
            param_count_value = None
        trainable_value = bool(getattr(layer, "trainable", False))
        rows.append(
            {
                "layer_name": layer_name,
                "output_shape": output_shape,
                "param_count": param_count_value,
                "param_text": f"{param_count_value:,}" if param_count_value is not None else "?",
                "trainable": trainable_value,
                "trainable_text": "yes" if trainable_value else "no",
            }
        )

    try:
        total_params_value: Optional[int] = int(keras_model.count_params())
    except Exception:
        total_params_value = None
    trainable_params_value = _count_keras_weight_params(list(getattr(keras_model, "trainable_weights", []) or []))
    non_trainable_params_value = _count_keras_weight_params(list(getattr(keras_model, "non_trainable_weights", []) or []))
    return {
        "title": "Model summary",
        "model_name": str(getattr(keras_model, "name", "model") or "model"),
        "rows": rows,
        "totals": {
            "total_params": total_params_value,
            "total_params_text": f"{total_params_value:,}" if total_params_value is not None else "?",
            "trainable_params": trainable_params_value,
            "trainable_params_text": f"{trainable_params_value:,}",
            "non_trainable_params": non_trainable_params_value,
            "non_trainable_params_text": f"{non_trainable_params_value:,}",
        },
    }


def _build_full_keras_summary_text(keras_model: Any) -> str:
    payload = _build_keras_summary_payload(keras_model)
    rows: List[Tuple[str, str, str, str]] = [
        (
            str(row.get("layer_name", "")),
            str(row.get("output_shape", "")),
            str(row.get("param_text", "?")),
            str(row.get("trainable_text", "")),
        )
        for row in list(payload.get("rows") or [])
    ]

    headers = ("Layer (type)", "Output Shape", "Param #", "Trainable")
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(str(value)))

    separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def _format_row(values: Tuple[str, str, str, str], is_header: bool = False) -> str:
        formatted_cells = []
        for index, value in enumerate(values):
            cell = str(value)
            if not is_header and index == 2:
                formatted_cells.append(f" {cell.rjust(widths[index])} ")
            else:
                formatted_cells.append(f" {cell.ljust(widths[index])} ")
        return "|" + "|".join(formatted_cells) + "|"

    summary_lines = [f'Model: "{payload.get("model_name", "model")}"', separator, _format_row(headers, is_header=True), separator]
    summary_lines.extend(_format_row(row) for row in rows)
    summary_lines.append(separator)

    totals = dict(payload.get("totals") or {})
    if totals.get("total_params_text"):
        summary_lines.append(f" Total params: {totals.get('total_params_text')}")
    summary_lines.append(f" Trainable params: {totals.get('trainable_params_text', '?')}")
    summary_lines.append(f" Non-trainable params: {totals.get('non_trainable_params_text', '?')}")
    return "\n".join(summary_lines)


def ui_load_h5(h5_file, use_logits: bool, include_summary: bool = True):
    if h5_file is None:
        return gr.Markdown("**Error**: Please upload a .h5 file."), gr.Dropdown(choices=[], value="", visible=False), gr.Markdown("", visible=False), *_hide_tf_model_controls()
    if STATE.splits is None:
        return gr.Markdown("**Error**: Please load an NPZ dataset first."), gr.Dropdown(choices=[], value="", visible=False), gr.Markdown("", visible=False), *_hide_tf_model_controls()

    h5_path = h5_file.name
    STATE.h5_path = h5_path

    try:
        classifier, info = build_art_keras_classifier(
            h5_path=h5_path,
            clip_values=(0.0, 1.0),
            channels_first=False,
            use_logits=bool(use_logits),
            preprocessing=(0.0, 1.0),
        )
    except Exception as e:
        return (
            gr.Markdown(f"**Failed to load/create ART KerasClassifier**: {type(e).__name__}: {e}"),
            gr.Dropdown(choices=[], value="", visible=False),
            gr.Markdown("", visible=False),
            *_hide_tf_model_controls(),
        )

    STATE.art_classifier = classifier
    STATE.keras_info = info

    # Capture Keras model.summary() text for UI display.
    model_summary_text = "(Summary generation skipped.)"
    if include_summary:
        model_summary_text = "(Unable to retrieve model.summary())"
        try:
            keras_model = getattr(classifier, "model", None)
            if keras_model is not None:
                model_summary_text = _build_full_keras_summary_text(keras_model)
        except Exception as e:
            model_summary_text = f"(Failed to capture model.summary(): {type(e).__name__}: {e})"

    # rebuild preprocess resize_hw to match model
    mh, mw, _mc = _model_expected_hw_c()
    if mh is not None and mw is not None and STATE.splits is not None:
        old_cfg = STATE.preprocess_cfg or PreprocessConfig()
        new_cfg = PreprocessConfig(
            resize_hw=(int(mh), int(mw)),
            normalize_mode=old_cfg.normalize_mode,
            estimate_n=old_cfg.estimate_n,
            keep_grayscale=old_cfg.keep_grayscale,
        )
        STATE.preprocess_cfg = new_cfg
        STATE.preprocess = build_preprocess(STATE.splits, new_cfg)

        # vis preprocess should follow same resize/keep_grayscale
        vis_cfg = PreprocessConfig(
            resize_hw=(int(mh), int(mw)),
            normalize_mode="imagenet_default",
            estimate_n=old_cfg.estimate_n,
            keep_grayscale=old_cfg.keep_grayscale,
        )
        STATE.preprocess_vis_cfg = vis_cfg
        STATE.preprocess_vis = build_preprocess(STATE.splits, vis_cfg)

    md = (
        f"**Keras .h5 + ART KerasClassifier created successfully**\n\n"
        f"- path: `{h5_path}`\n"
        f"- input_shape: `{info.input_shape}`\n"
        f"- output_shape: `{info.output_shape}`\n"
        f"- nb_classes: `{info.nb_classes}`\n"
        f"- layers: `{len(info.layer_names)}`\n"
        f"- preprocess resize_hw: `{STATE.preprocess_cfg.resize_hw if STATE.preprocess_cfg else None}`\n"
        f"- preprocess keep_grayscale: `{STATE.preprocess_cfg.keep_grayscale if STATE.preprocess_cfg else None}`\n"
    )
    if include_summary:
        md += f"\n### Model summary (full view)\n```\n{model_summary_text}\n```\n"

    layer_choices = info.layer_names if info.layer_names else []
    default_feature = layer_choices[-2] if len(layer_choices) >= 2 else (layer_choices[0] if layer_choices else "")
    return (
        gr.Markdown(md),
        gr.Dropdown(choices=layer_choices, value=default_feature, allow_custom_value=True, visible=True),
        gr.Markdown(f"Default feature_layer: `{default_feature}`", visible=True),
        *_show_tf_model_controls("Hidden Trigger Backdoor (ART)"),
    )


def _pick_default_torch_layer(layers: List[str]) -> str:
    if "net.4" in layers:
        return "net.4"
    return layers[-1] if layers else ""


def _torch_supports_activation_hooks(info: Optional[TrainablePackageInfo]) -> bool:
    return bool(info is not None and getattr(info, "supports_activation_hooks", False))


def ui_validate_torch_model(
    model_file,
    device: str,
):
    if model_file is None:
        return (
            gr.Markdown("**Error**: Please upload a PyTorch .pt file."),
            gr.Dropdown(choices=[], value="", visible=False),
            gr.Markdown("", visible=False),
            *_hide_torch_attack_controls(),
            *ui_update_torch_gm_visibility(""),
            ui_update_torch_poison_fraction_visibility(""),
        )
    if STATE.splits is None:
        return (
            gr.Markdown("**Error**: Please load an NPZ dataset in the Data (NPZ) tab first."),
            gr.Dropdown(choices=[], value="", visible=False),
            gr.Markdown("", visible=False),
            *_hide_torch_attack_controls(),
            *ui_update_torch_gm_visibility(""),
            ui_update_torch_poison_fraction_visibility(""),
        )

    num_classes = STATE.splits.num_classes
    preferred_shape: Optional[Tuple[int, int, int]] = None
    if STATE.preprocess_cfg is not None and STATE.splits.x_train.ndim == 4:
        h, w = STATE.preprocess_cfg.resize_hw
        fmt = getattr(STATE.splits, "format", "NHWC")
        if fmt == "NCHW":
            c = int(STATE.splits.x_train.shape[1])
        else:
            c = int(STATE.splits.x_train.shape[3])
        preferred_shape = (int(c), int(h), int(w))

    STATE.torch_model_path = model_file.name

    try:
        classifier, info = load_trainable_package(
            model_path=model_file.name,
            num_classes=num_classes,
            device=device,
            input_shape_chw=preferred_shape,
        )
    except TrainablePackageError as exc:
        return (
            gr.Markdown(f"**Validation failed**: TrainablePackageError: {exc}"),
            gr.Dropdown(choices=[], value="", visible=False),
            gr.Markdown("", visible=False),
            *_hide_torch_attack_controls(),
            *ui_update_torch_gm_visibility(""),
            ui_update_torch_poison_fraction_visibility(""),
        )
    except Exception as exc:
        return (
            gr.Markdown(f"**Validation failed**: {type(exc).__name__}: {exc}"),
            gr.Dropdown(choices=[], value="", visible=False),
            gr.Markdown("", visible=False),
            *_hide_torch_attack_controls(),
            *ui_update_torch_gm_visibility(""),
            ui_update_torch_poison_fraction_visibility(""),
        )

    STATE.torch_classifier = classifier
    STATE.torch_info = info

    if STATE.splits is not None:
        old_cfg = STATE.preprocess_cfg or PreprocessConfig()
        _, mh, mw = info.input_shape_chw
        new_cfg = PreprocessConfig(
            resize_hw=(int(mh), int(mw)),
            normalize_mode=old_cfg.normalize_mode,
            estimate_n=old_cfg.estimate_n,
            keep_grayscale=old_cfg.keep_grayscale,
        )
        STATE.preprocess_cfg = new_cfg
        STATE.preprocess = build_preprocess(STATE.splits, new_cfg)

        vis_cfg = PreprocessConfig(
            resize_hw=(int(mh), int(mw)),
            normalize_mode="imagenet_default",
            estimate_n=old_cfg.estimate_n,
            keep_grayscale=old_cfg.keep_grayscale,
        )
        STATE.preprocess_vis_cfg = vis_cfg
        STATE.preprocess_vis = build_preprocess(STATE.splits, vis_cfg)

    supported: List[str] = []
    if _torch_supports_activation_hooks(info):
        try:
            all_layers = list_named_module_layers(classifier.model)
            supported = filter_supported_activation_layers(classifier, all_layers, info.input_shape_chw)
        except Exception:
            supported = []

        if not supported:
            try:
                supported = list_named_module_layers(classifier.model)
            except Exception:
                supported = []

    STATE.torch_feature_layers = supported
    default_layer = _pick_default_torch_layer(supported)

    hint_lines = [f"- {ln}" for ln in supported[:20]]
    if len(supported) > 20:
        hint_lines.append(f"... ({len(supported)} layers total)")
    if _torch_supports_activation_hooks(info):
        hint_md = "**Supported feature_layer values (ready to use):**\n\n" + ("\n".join(hint_lines) if hint_lines else "(No supported layers found)")
    else:
        hint_md = (
            "**TorchScript Limitation**\n\n"
            "- This model is a TorchScript ScriptModule, so ART cannot register forward hooks on it.\n"
            "- Features that require intermediate activations are therefore unavailable: Feature Collision, Spectral Signature, and Activation Defence.\n"
            f"- Recommended alternatives: `{TORCH_GM_ATTACK_NAME}`, `{TORCH_SLEEPER_ATTACK_NAME}`, `Backdoor Poisoning (ART, PyTorch)`, or provide a non-TorchScript serialized nn.Module."
        )

    default_attack = "Feature Collision (ART, PyTorch)" if _torch_supports_activation_hooks(info) else TORCH_GM_ATTACK_NAME

    status_md = (
        f"**PyTorch .pt validated successfully**\n\n"
        f"- path: `{model_file.name}`\n"
        f"- source_type: `{info.source_type}`\n"
        f"- device: `{info.device}`\n"
        f"- input_shape(CHW): `{info.input_shape_chw}`\n"
        f"- num_classes: `{info.num_classes}`\n"
        f"- supports_activation_hooks: `{info.supports_activation_hooks}`\n"
        f"- preprocess resize_hw: `{STATE.preprocess_cfg.resize_hw if STATE.preprocess_cfg else None}`\n"
        f"- supported feature_layer count: `{len(supported)}`\n"
        f"- default feature_layer: `{default_layer}`\n"
    )

    return (
        gr.Markdown(status_md),
        gr.Dropdown(choices=supported, value=default_layer, visible=_torch_supports_activation_hooks(info)),
        gr.Markdown(hint_md, visible=True),
        *_show_torch_attack_controls(default_attack),
        *ui_update_torch_gm_visibility(default_attack),
        ui_update_torch_poison_fraction_visibility(default_attack),
    )


def _svm_model_file_name(svm_model_file) -> Optional[str]:
    if svm_model_file is None:
        return None
    name = getattr(svm_model_file, "name", None)
    return str(name) if name else None


def _build_svm_validation_signature(
    *,
    svm_model_mode: str,
    svm_model_file,
    svm_kernel: str,
    svm_c: float,
    svm_degree: int,
    svm_gamma: str,
    svm_coef0: float,
    svm_tol: float,
    svm_max_iter: int,
) -> str:
    mode = str(svm_model_mode)
    payload: Dict[str, Any] = {
        "svm_model_mode": mode,
        "svm_model_file": _svm_model_file_name(svm_model_file) if mode == "load_existing" else None,
    }
    if mode != "load_existing":
        payload["svm_params"] = {
            "kernel": str(svm_kernel),
            "C": float(svm_c),
            "degree": int(svm_degree),
            "gamma": str(svm_gamma).strip(),
            "coef0": float(svm_coef0),
            "tol": float(svm_tol),
            "max_iter": int(svm_max_iter),
        }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def ui_update_svm_mode_controls(svm_model_mode: str):
    use_loaded_model = str(svm_model_mode) == "load_existing"
    STATE.svm_validated_signature = None
    note = (
        "**Note**: In load_existing mode, the uploaded SVC model's resolved hyperparameters are used. The SVC fields are disabled; re-validate after switching modes."
        if use_loaded_model
        else "**Note**: Switched to train_new mode. Re-validate the sklearn SVC configuration after changing any SVC field."
    )
    field_update = gr.update(interactive=not use_loaded_model)
    return (
        field_update,
        field_update,
        field_update,
        field_update,
        field_update,
        field_update,
        field_update,
        gr.Markdown(note),
        gr.update(visible=False),
    )


def ui_mark_svm_validation_stale(svm_model_mode: str):
    STATE.svm_validated_signature = None
    mode = str(svm_model_mode)
    if mode == "load_existing":
        message = "**Note**: The SVM model file or mode changed. Please re-run 'Validate sklearn SVC configuration' first."
    else:
        message = "**Note**: The SVC fields changed. Please re-run 'Validate sklearn SVC configuration' first."
    return gr.Markdown(message), gr.update(visible=False)


def ui_validate_svm_model(
    svm_model_mode: str,
    svm_model_file,
    svm_kernel: str,
    svm_c: float,
    svm_degree: int,
    svm_gamma: str,
    svm_coef0: float,
    svm_tol: float,
    svm_max_iter: int,
):
    validation_signature = _build_svm_validation_signature(
        svm_model_mode=svm_model_mode,
        svm_model_file=svm_model_file,
        svm_kernel=svm_kernel,
        svm_c=svm_c,
        svm_degree=svm_degree,
        svm_gamma=svm_gamma,
        svm_coef0=svm_coef0,
        svm_tol=svm_tol,
        svm_max_iter=svm_max_iter,
    )
    if STATE.tabular_splits is None:
        STATE.svm_validated_signature = None
        return gr.Markdown("**Error**: Please load a tabular dataset first."), gr.update(visible=False)

    splits = STATE.tabular_splits
    if int(splits.num_classes) != 2:
        STATE.svm_validated_signature = None
        return (
            gr.Markdown(
                f"**Error**: The current SVM poisoning pipeline only supports binary datasets. Current num_classes={splits.num_classes}."
            ),
            gr.update(visible=False),
        )

    try:
        if str(svm_model_mode) == "load_existing":
            if svm_model_file is None:
                STATE.svm_validated_signature = None
                return gr.Markdown("**Error**: Please upload a .joblib or .pkl SVC model."), gr.update(visible=False)
            classifier, info, resolved_params = load_sklearn_svc_model(
                model_path=svm_model_file.name,
                x_refit=splits.x_train,
                y_refit=splits.y_train,
            )
        else:
            requested_params = SVMClassifierParams(
                kernel=str(svm_kernel),
                C=float(svm_c),
                degree=int(svm_degree),
                gamma=str(svm_gamma).strip(),
                coef0=float(svm_coef0),
                tol=float(svm_tol),
                max_iter=int(svm_max_iter),
                random_state=_generate_run_seed(),
            )
            classifier, info, resolved_params = train_sklearn_svc_classifier(
                x_train=splits.x_train,
                y_train=splits.y_train,
                svm_params=requested_params,
            )
    except Exception as exc:
        STATE.svm_validated_signature = None
        return gr.Markdown(f"**SVM validation failed**: {type(exc).__name__}: {exc}"), gr.update(visible=False)

    STATE.svm_classifier = classifier
    STATE.svm_info = info
    STATE.svm_classifier_params = resolved_params
    STATE.svm_model_mode = str(svm_model_mode)
    STATE.svm_validated_signature = validation_signature

    train_acc = _eval_sklearn_art_classifier(classifier, splits.x_train, splits.y_train)
    val_acc = _eval_sklearn_art_classifier(classifier, splits.x_val, splits.y_val)
    test_acc = _eval_sklearn_art_classifier(classifier, splits.x_test, splits.y_test)

    status_md = (
        f"**SVM pipeline validated successfully**\n\n"
        f"- mode: `{svm_model_mode}`\n"
        f"- source_type: `{info.source_type}`\n"
        f"- model_path: `{info.model_path}`\n"
        f"- feature_dim: `{info.feature_dim}`\n"
        f"- num_classes: `{info.num_classes}`\n"
        f"- clip_values: `{info.clip_values}`\n"
        f"- train_acc: `{train_acc:.4f}`\n"
        f"- val_acc: `{val_acc:.4f}`\n"
        f"- test_acc: `{test_acc:.4f}`\n"
        f"- svm_params: `{json.dumps(info.svm_params, ensure_ascii=False)}`\n"
        f"- label_mapping: `{json.dumps({str(k): v for k, v in splits.label_mapping.items()}, ensure_ascii=False)}`\n"
        f"- note: `run pipeline will fit on the current tabular dataset using these SVC hyperparameters.`"
    )
    return gr.Markdown(status_md), gr.update(visible=True)


def _build_svm_selected_param_summary(
    *,
    train_mode: str,
    max_train_samples: str,
    seed: int,
    svm_model_mode: str,
    svm_info: Optional[SKLearnSVCInfo],
    svm_params: SVMClassifierParams,
    poison_params: SVMPoisoningParams,
) -> str:
    max_train_value = max_train_samples if train_mode == "Quick" else "all"
    lines = [
        "=== Selected Parameters (SVM Tabular) ===",
        f"train_mode: {train_mode}",
        f"max_train_samples: {max_train_value}",
        f"seed: {seed}",
        f"svm_model_mode: {svm_model_mode}",
        f"svm_source_type: {svm_info.source_type if svm_info is not None else 'unknown'}",
        f"svm_feature_dim: {svm_info.feature_dim if svm_info is not None else 'unknown'}",
        f"svm_clip_values: {svm_info.clip_values if svm_info is not None else 'unknown'}",
        f"svm_kernel: {svm_params.kernel}",
        f"svm_C: {svm_params.C}",
        f"svm_degree: {svm_params.degree}",
        f"svm_gamma: {svm_params.gamma}",
        f"svm_coef0: {svm_params.coef0}",
        f"svm_tol: {svm_params.tol}",
        f"svm_max_iter: {svm_params.max_iter}",
        f"poison_step: {poison_params.step}",
        f"poison_eps: {poison_params.eps}",
        f"poison_max_iter: {poison_params.max_iter}",
        f"poison_fraction: {poison_params.poison_fraction}",
        f"poison_count: {poison_params.poison_count}",
        f"source_class: {poison_params.source_class if poison_params.source_class is not None else 'all'}",
        f"target_class: {poison_params.target_class if poison_params.target_class is not None else 'flip'}",
    ]
    return "\n".join(lines)


def ui_run_full_svm(
    train_mode: str,
    max_train_samples: str,
    svm_model_mode: str,
    svm_model_file,
    svm_kernel: str,
    svm_c: float,
    svm_degree: int,
    svm_gamma: str,
    svm_coef0: float,
    svm_tol: float,
    svm_max_iter: int,
    svm_poison_step: float,
    svm_poison_eps: float,
    svm_poison_max_iter: int,
    svm_poison_fraction: float,
    svm_poison_count: str,
    svm_source_class: str,
    svm_target_class: str,
):
    if STATE.workflow_running and not STATE.interrupt_confirmed:
        yield _build_workflow_already_running_outputs()
        return
    _prepare_workflow_run("svm")
    if STATE.tabular_splits is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start SVM pipeline",
            progress_state="error",
            progress_detail="Please load a tabular dataset first.",
            run_log="Please load a tabular dataset first.",
        )
        return
    if STATE.svm_classifier_params is None or STATE.svm_info is None or STATE.svm_model_mode is None or STATE.svm_validated_signature is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start SVM pipeline",
            progress_state="error",
            progress_detail="Please validate the SVM model configuration first.",
            run_log="Please validate the SVM model configuration first.",
        )
        return

    current_validation_signature = _build_svm_validation_signature(
        svm_model_mode=svm_model_mode,
        svm_model_file=svm_model_file,
        svm_kernel=svm_kernel,
        svm_c=svm_c,
        svm_degree=svm_degree,
        svm_gamma=svm_gamma,
        svm_coef0=svm_coef0,
        svm_tol=svm_tol,
        svm_max_iter=svm_max_iter,
    )
    if current_validation_signature != STATE.svm_validated_signature:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start SVM pipeline",
            progress_state="error",
            progress_detail="The SVM configuration changed. Please re-run 'Validate sklearn SVC configuration' first.",
            run_log="The SVM configuration changed. Please re-run 'Validate sklearn SVC configuration' first.",
        )
        return

    splits = STATE.tabular_splits
    if int(splits.num_classes) != 2:
        message = f"Only binary tabular datasets are currently supported. Received num_classes={splits.num_classes}"
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start SVM pipeline",
            progress_state="error",
            progress_detail=message,
            run_log=message,
        )
        return

    run_seed = _generate_run_seed()
    seed_everything(run_seed)
    np.random.seed(run_seed)

    x_train_fit, y_train_fit = _subsample_train(splits.x_train, splits.y_train, train_mode, max_train_samples, run_seed)
    source_class = None if str(svm_source_class) == "all" else int(svm_source_class)
    target_class = None if str(svm_target_class) == "flip" else int(svm_target_class)

    poison_params = SVMPoisoningParams(
        step=float(svm_poison_step),
        eps=float(svm_poison_eps),
        max_iter=int(svm_poison_max_iter),
        poison_fraction=float(svm_poison_fraction),
        poison_count=_parse_optional_int(svm_poison_count),
        source_class=source_class,
        target_class=target_class,
        verbose=False,
    )

    param_summary = _build_svm_selected_param_summary(
        train_mode=train_mode,
        max_train_samples=max_train_samples,
        seed=run_seed,
        svm_model_mode=STATE.svm_model_mode,
        svm_info=STATE.svm_info,
        svm_params=STATE.svm_classifier_params,
        poison_params=poison_params,
    )
    dataset_file_name = _display_uploaded_name(STATE.tabular_path, getattr(STATE, "tabular_display_name", None))
    model_file_name = _display_uploaded_name(
        STATE.svm_info.model_path if STATE.svm_info else None,
        getattr(STATE, "svm_model_display_name", None),
        fallback="trained_in_session",
    )
    log_lines: List[str] = ["== SVM Pipeline ==", "Initialize execution environment"]

    def log(message: str) -> None:
        text = str(message)
        log_lines.append(text)
        _emit_live_workflow_log(text)

    log(f"dataset_file={dataset_file_name}")
    log(f"model_file={model_file_name}")
    log(f"run_seed={run_seed}")

    def emit(
        progress_value: float,
        stage: str,
        *,
        detail: str = "",
        state: str = "running",
        metrics_text: str = "",
        plot_primary=None,
        zip_file=None,
        gallery=None,
        interrupt_button_update=None,
        interrupt_message_update=None,
        interrupt_confirm_button_update=None,
        interrupt_cancel_button_update=None,
    ):
        return _build_workflow_outputs(
            progress=progress_value,
            progress_stage=stage,
            progress_state=state,
            progress_detail=detail,
            param_summary=param_summary,
            run_log=_compose_workflow_log(log_lines, stage, detail),
            metrics_md=metrics_text,
            plot_a=plot_primary,
            plot_b=None,
            plot_c=None,
            plot_d=None,
            download_zip=zip_file,
            poisoned_gallery=gallery,
            interrupt_button_update=interrupt_button_update,
            interrupt_message_update=interrupt_message_update,
            interrupt_confirm_button_update=interrupt_confirm_button_update,
            interrupt_cancel_button_update=interrupt_cancel_button_update,
        )

    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    yield emit(
        0.05,
        "Prepare SVM pipeline",
        detail="Create output directory and collect environment info",
        interrupt_button_update=_interrupt_button_running_update(),
        interrupt_message_update=interrupt_message_update,
        interrupt_confirm_button_update=interrupt_confirm_button_update,
        interrupt_cancel_button_update=interrupt_cancel_button_update,
    )
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    run_id = make_run_id()
    run_dir = os.path.join(".", "run", run_id)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "plots"))
    ensure_dir(os.path.join(run_dir, "artifacts"))
    ensure_dir(os.path.join(run_dir, "artifacts", "attack"))
    ensure_dir(os.path.join(run_dir, "artifacts", "defense"))

    env = collect_env_info()
    save_json(os.path.join(run_dir, "env.json"), env)
    log(f"run_id={run_id}")
    log("Output directory and env.json created")
    yield emit(0.2, "Run SVM poisoning", detail="ART SVM attack + retraining + evaluation")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    try:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        with _capture_external_logs(log):
            x_train_poisoned, y_train_poisoned, poisoned_indices, attack_meta = run_svm_poisoning_attack(
                x_train=x_train_fit,
                y_train=y_train_fit,
                x_val=splits.x_val,
                y_val=splits.y_val,
                x_test=splits.x_test,
                y_test=splits.y_test,
                svm_params=STATE.svm_classifier_params,
                poison_params=poison_params,
                seed=run_seed,
                interrupt_check=_should_interrupt_workflow,
            )
    except SVMAttackInterrupted:
        log("Interrupt confirmed. SVM poisoning stopped at a safe checkpoint.")
        yield _build_interrupted_reset_outputs("Interrupt request submitted. SVM poisoning stopped at a safe checkpoint.")
        return
    except Exception as exc:
        message = f"SVM poisoning failed: {type(exc).__name__}: {exc}"
        log(message)
        yield emit(0.2, "SVM poisoning failed", detail=message, state="error")
        return

    baseline_metrics = attack_meta.get("baseline_metrics", {})
    poisoned_metrics = attack_meta.get("poisoned_metrics", {})
    log(f"poison_count={int(attack_meta.get('poison_count', 0))}")
    log(f"baseline test_acc={float(baseline_metrics.get('test_acc') or 0.0):.4f}")
    log(f"poisoned test_acc={float(poisoned_metrics.get('test_acc') or 0.0):.4f}")
    yield emit(0.72, "Generate SVM report", detail="Write attack artifacts and plots")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    save_json(os.path.join(run_dir, "artifacts", "attack", "poisoned_indices.json"), {"poisoned_indices": poisoned_indices})
    save_json(os.path.join(run_dir, "artifacts", "attack", "attack_meta.json"), attack_meta)

    metrics_bar_path = os.path.join(run_dir, "plots", "metrics_bar.png")
    plot_svm_poisoning_metrics(
        out_path=metrics_bar_path,
        baseline_acc=float(baseline_metrics.get("test_acc") or 0.0),
        poisoned_acc=float(poisoned_metrics.get("test_acc") or 0.0),
        baseline_clean_seed_rate=float(baseline_metrics.get("target_rate_on_clean_seed_points") or 0.0),
        poisoned_clean_seed_rate=float(poisoned_metrics.get("target_rate_on_clean_seed_points") or 0.0),
        poisoned_poison_seed_rate=float(poisoned_metrics.get("target_rate_on_poison_points") or 0.0),
    )

    final_svm_model = SVC(
        C=float(STATE.svm_classifier_params.C),
        kernel=str(STATE.svm_classifier_params.kernel),
        degree=int(STATE.svm_classifier_params.degree),
        gamma=STATE.svm_classifier_params.gamma,
        coef0=float(STATE.svm_classifier_params.coef0),
        tol=float(STATE.svm_classifier_params.tol),
        max_iter=int(STATE.svm_classifier_params.max_iter),
        random_state=STATE.svm_classifier_params.random_state,
    )
    final_svm_model.fit(x_train_poisoned, y_train_poisoned)

    boundary_plot_path = None
    feature_dim = int(x_train_poisoned.shape[1]) if x_train_poisoned.ndim == 2 else 0
    if feature_dim == 2:
        boundary_plot_path = os.path.join(run_dir, "plots", "decision_boundary.png")
        plot_svm_decision_boundary(
            boundary_plot_path,
            model=final_svm_model,
            clean_x=x_train_fit,
            clean_y=y_train_fit,
            poison_x=x_train_poisoned[poisoned_indices],
            poison_y=y_train_poisoned[poisoned_indices],
            title="Poisoned SVM Decision Boundary",
        )
        boundary_note = "2D decision boundary generated from the poisoned SVC."
    else:
        boundary_note = f"Decision boundary visualization unavailable: feature_dim={feature_dim} (2D only)."
    log(boundary_note)

    attack_result = {k: v for k, v in attack_meta.items() if k not in {"baseline_metrics", "poisoned_metrics"}}
    attack_result["poisoned_metrics"] = poisoned_metrics
    attack_result["decision_boundary"] = {
        "available": bool(boundary_plot_path),
        "feature_dim": feature_dim,
        "note": boundary_note,
    }

    final_model_artifact: Dict[str, Any] = {}
    try:
        final_model_artifact = _export_svm_final_model_package(
            run_dir,
            final_svm_model,
            {
                "framework": "sklearn_svm",
                "package_type": "final_model",
                "source_model_file": model_file_name,
                "train_mode": train_mode,
                "max_train_samples": max_train_samples if train_mode == "Quick" else "all",
                "svm_params": asdict(STATE.svm_classifier_params),
                "poison_params": asdict(poison_params),
                "baseline": baseline_metrics,
                "attack": attack_result,
                "boundary_visualization": {
                    "available": bool(boundary_plot_path),
                    "feature_dim": feature_dim,
                    "note": boundary_note,
                },
                "note": "SVM workflow has no defense stage; this package contains the final poisoned SVC and its metadata.",
            },
        )
        log("Final SVM model package created")
    except Exception as exc:
        log(f"Final SVM model package export failed: {exc}")
    report = RunReport(
        meta={"run_id": run_id, "output_dir": run_dir, "framework": "sklearn_svm", "seed_source": "auto_random"},
        environment=env,
        seed=run_seed,
        data={
            **splits.to_summary_dict(),
            "dataset_path": STATE.tabular_path,
            "dataset_file_name": dataset_file_name,
        },
        preprocess={"type": "tabular", "clip_values": attack_meta.get("clip_values")},
        model={
            "mode": STATE.svm_model_mode,
            "model_file_name": model_file_name,
            "info": {
                "source_type": STATE.svm_info.source_type,
                "model_path": STATE.svm_info.model_path,
                "feature_dim": STATE.svm_info.feature_dim,
                "num_classes": STATE.svm_info.num_classes,
                "clip_values": list(STATE.svm_info.clip_values),
            },
            "svm_params": asdict(STATE.svm_classifier_params),
        },
        results={
            "baseline": baseline_metrics,
            "attack": attack_result,
            "defense": [],
            "per_defense_metrics": [],
            "final_filter": {},
            "post_defense": {},
            "poisoned_samples": {"count": 0, "items": []},
            "defended_model": final_model_artifact,
        },
        plots={
            "metrics_bar": os.path.join(run_dir, "plots", "metrics_bar.png"),
            "decision_boundary": os.path.join("plots", "decision_boundary.png") if boundary_plot_path else "",
        },
    )
    results_payload = {
        "baseline": baseline_metrics,
        "attack": attack_result,
        "defense": [],
        "per_defense_metrics": [],
        "final_filter": {},
        "post_defense": {},
        "defended_model": final_model_artifact,
    }
    write_run_report(report, run_dir)
    zip_path = zip_dir(run_dir)
    STATE.last_run_dir = run_dir
    STATE.last_run_metrics = results_payload
    STATE.last_run_pipeline = "SVM"
    STATE.last_run_plot_paths = {
        "a": metrics_bar_path,
        "a_accuracy": None,
        "a_secondary": None,
        "b": None,
        "c": boundary_plot_path,
        "d": None,
    }
    run_log = "\n".join(
        [
            "== SVM Baseline ==",
            f"test_acc={float(baseline_metrics.get('test_acc') or 0.0):.4f}",
            f"target_rate_on_clean_seed_points={float(baseline_metrics.get('target_rate_on_clean_seed_points') or 0.0):.4f}",
            "== SVM Poisoned ==",
            f"test_acc={float(poisoned_metrics.get('test_acc') or 0.0):.4f}",
            f"target_rate_on_clean_seed_points={float(poisoned_metrics.get('target_rate_on_clean_seed_points') or 0.0):.4f}",
            f"target_rate_on_poison_points={float(poisoned_metrics.get('target_rate_on_poison_points') or 0.0):.4f}",
            f"poison_count={int(attack_meta.get('poison_count', 0))}",
        ]
    )
    metrics_md = (
        f"### SVM Poisoning Metrics\n"
        f"- run seed: **{run_seed}**\n"
        f"- dataset file: **{dataset_file_name}**\n"
        f"- model file: **{model_file_name}**\n"
        f"- baseline test acc: **{float(baseline_metrics.get('test_acc') or 0.0):.4f}**\n"
        f"- poisoned test acc: **{float(poisoned_metrics.get('test_acc') or 0.0):.4f}**\n"
        f"- baseline target rate on clean seed points: **{float(baseline_metrics.get('target_rate_on_clean_seed_points') or 0.0):.4f}**\n"
        f"- poisoned target rate on clean seed points: **{float(poisoned_metrics.get('target_rate_on_clean_seed_points') or 0.0):.4f}**\n"
        f"- poisoned target rate on poison points: **{float(poisoned_metrics.get('target_rate_on_poison_points') or 0.0):.4f}**\n"
        f"- poison_count: **{int(attack_meta.get('poison_count', 0))}**\n"
        f"- boundary visualization: **{boundary_note}**\n"
        f"- output: `{run_dir}`\n"
    )
    final_run_log = "\n".join(log_lines + ["", run_log])
    log("Report and zip archive created")
    yield _build_workflow_outputs(
        progress=1.0,
        progress_stage="SVM pipeline completed",
        progress_state="success",
        progress_detail="Baseline, poisoning, and report generation completed",
        param_summary=param_summary,
        run_log=final_run_log,
        metrics_md=metrics_md,
        plot_a=os.path.join(run_dir, "plots", "metrics_bar.png"),
        plot_b=None,
        plot_c=boundary_plot_path,
        plot_d=None,
        download_zip=zip_path,
        poisoned_gallery=[],
    )
    return


def ui_run_full_tf(
    train_mode: str,
    max_train_samples: str,
    epochs: int,
    batch_size: int,
    attack_train_init: str,
    defense_train_init: str,
    feature_layer: str,
    use_logits: bool,
    preprocess_choice: str,  # NEW
    attack_name: str,
    target_mode: str,  # NEW: "Specific classes" or "All classes"
    target_label: int | str,  # Can now be int or comma-separated string
    source_label: int,
    poison_fraction: float,
    cl_use_robust_proxy: bool,
    cl_proxy_epochs: int,
    cl_proxy_batch_size: int,
    cl_proxy_eps: float,
    cl_proxy_eps_step: float,
    cl_proxy_max_iter: int,
    cl_proxy_num_random_init: int,
    trigger_image,
    trigger_mask,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    cl_eps: float,
    cl_eps_step: float,
    cl_max_iter: int,
    ht_learning_rate: float,
    ht_decay_coeff: float,
    ht_decay_iter: int,
    ht_max_iter: int,
    gm_percent_poison: float,
    gm_epsilon: float,
    gm_max_trials: int,
    gm_max_epochs: int,
    gm_batch_size: int,
    do_spectral: bool,
    do_activation: bool,
    activation_nb_clusters: int,
    activation_nb_dims: int,
    activation_reduce: str,
    activation_cluster_analysis: str,
    activation_ex_re_threshold: str,
    do_neural_cleanse: bool,
    nc_input_layer: int,
    nc_output_layer: int,
    nc_steps: int,
    nc_init_cost: float,
    nc_norm: str,
    nc_learning_rate: float,
    nc_attack_success_threshold: float,
    nc_patience: int,
    nc_early_stop: bool,
    nc_early_stop_threshold: float,
    nc_early_stop_patience: int,
    nc_cost_multiplier: float,
    nc_mitigation_types: List[str],
    spectral_eps_multiplier: float,
    spectral_reject_rate_target: float,
    activation_reject_rate_target: float,
):
    if STATE.workflow_running and not STATE.interrupt_confirmed:
        yield _build_workflow_already_running_outputs()
        return
    _prepare_workflow_run("tf")
    if STATE.splits is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start TF pipeline",
            progress_state="error",
            progress_detail="Please load an NPZ dataset first.",
            run_log="Please load an NPZ dataset first.",
        )
        return
    if STATE.h5_path is None or STATE.art_classifier is None or STATE.keras_info is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start TF pipeline",
            progress_state="error",
            progress_detail="Please load a .h5 model and validate it first.",
            run_log="Please load a .h5 model and validate it first.",
        )
        return
    if not feature_layer and attack_name == "Hidden Trigger Backdoor (ART)":
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start TF pipeline",
            progress_state="error",
            progress_detail="Hidden Trigger requires a feature_layer selection.",
            run_log="Hidden Trigger requires a feature_layer selection.",
        )
        return
    if trigger_image is None or trigger_mask is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start TF pipeline",
            progress_state="error",
            progress_detail="Please upload both a trigger image and a trigger mask.",
            run_log="Please upload both a trigger image and a trigger mask.",
        )
        return

    activation_nb_clusters = _normalize_activation_nb_clusters(
        activation_cluster_analysis,
        activation_nb_clusters,
    )

    effective_max_train_samples = max_train_samples if train_mode == "Quick" else "all"

    run_seed = _generate_run_seed()
    seed_everything(run_seed)
    np.random.seed(run_seed)

    splits = STATE.splits
    clf = STATE.art_classifier

    # Build preprocess for TF pipeline according to selection
    preprocess_tf = _choose_tf_inputs(preprocess_choice, splits)

    # For visualization: always raw01-like (normalize=False)
    preprocess_vis = STATE.preprocess_vis or preprocess_tf

    run_id = make_run_id()
    run_dir = os.path.join(".", "run", run_id)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "plots"))
    ensure_dir(os.path.join(run_dir, "artifacts"))
    ensure_dir(os.path.join(run_dir, "artifacts", "attack"))
    ensure_dir(os.path.join(run_dir, "artifacts", "defense"))

    env = collect_env_info()
    save_json(os.path.join(run_dir, "env.json"), env)

    # TF inputs
    if preprocess_choice == "raw[0,1]":
        # IMPORTANT: no mean/std normalize, just /255 via TF.to_tensor (which yields [0,1])
        x_train = preprocess_tf.to_numpy_nhwc(splits.x_train, normalize=False)
        x_val = preprocess_tf.to_numpy_nhwc(splits.x_val, normalize=False)
        x_test = preprocess_tf.to_numpy_nhwc(splits.x_test, normalize=False)
    else:
        x_train = preprocess_tf.to_numpy_nhwc(splits.x_train, normalize=True)
        x_val = preprocess_tf.to_numpy_nhwc(splits.x_val, normalize=True)
        x_test = preprocess_tf.to_numpy_nhwc(splits.x_test, normalize=True)

    y_train = splits.y_train.astype(np.int64)
    y_val = splits.y_val.astype(np.int64)
    y_test = splits.y_test.astype(np.int64)

    # Subsample consistently
    x_train_fit, y_train_fit = _subsample_train(x_train, y_train, train_mode, max_train_samples, run_seed)

    # Also build raw01-for-display aligned with x_train_fit
    x_train_raw01 = preprocess_vis.to_numpy_nhwc(splits.x_train, normalize=False)
    x_train_raw01_fit, _ = _subsample_train(x_train_raw01, y_train, train_mode, max_train_samples, run_seed)

    # Parse target_label early: can be string (from UI) or int
    # For ASR: use first/primary target; For CASR: may use full list
    if isinstance(target_label, str):
        try:
            target_label_list = [int(x.strip()) for x in target_label.split(",")]
        except ValueError:
            target_label_list = [int(target_label)]
    else:
        target_label_list = [int(target_label)]
    
    target_label_primary = target_label_list[0]  # For attacks that require a single primary target.
    eval_cfg = _resolve_tf_eval_config(
        attack_name,
        target_label_list=target_label_list,
        nb_classes=STATE.keras_info.nb_classes,
        source_label=int(source_label),
    )
    param_summary_text = _build_tf_selected_param_summary(
        train_mode=train_mode,
        max_train_samples=effective_max_train_samples,
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=run_seed,
        attack_train_init=attack_train_init,
        defense_train_init=defense_train_init,
        preprocess_choice=preprocess_choice,
        attack_name=attack_name,
        target_mode=target_mode,
        target_label=target_label,
        source_label=int(source_label),
        poison_fraction=float(poison_fraction),
        feature_layer=feature_layer,
        trigger_location=trigger_location,
        trigger_alpha=float(trigger_alpha),
        trigger_scale=float(trigger_scale),
        cl_eps=float(cl_eps),
        cl_eps_step=float(cl_eps_step),
        cl_max_iter=int(cl_max_iter),
        ht_learning_rate=float(ht_learning_rate),
        ht_decay_coeff=float(ht_decay_coeff),
        ht_decay_iter=int(ht_decay_iter),
        ht_max_iter=int(ht_max_iter),
        cl_use_robust_proxy=bool(cl_use_robust_proxy),
        cl_proxy_epochs=int(cl_proxy_epochs),
        cl_proxy_batch_size=int(cl_proxy_batch_size),
        cl_proxy_eps=float(cl_proxy_eps),
        cl_proxy_eps_step=float(cl_proxy_eps_step),
        cl_proxy_max_iter=int(cl_proxy_max_iter),
        cl_proxy_num_random_init=int(cl_proxy_num_random_init),
        do_spectral=bool(do_spectral),
        do_activation=bool(do_activation),
        activation_nb_clusters=int(activation_nb_clusters),
        activation_nb_dims=int(activation_nb_dims),
        activation_reduce=str(activation_reduce),
        activation_cluster_analysis=str(activation_cluster_analysis),
        activation_ex_re_threshold=str(activation_ex_re_threshold),
        do_neural_cleanse=bool(do_neural_cleanse),
        nc_input_layer=int(nc_input_layer),
        nc_output_layer=int(nc_output_layer),
        nc_steps=int(nc_steps),
        nc_init_cost=float(nc_init_cost),
        nc_norm=nc_norm,
        nc_learning_rate=float(nc_learning_rate),
        nc_attack_success_threshold=float(nc_attack_success_threshold),
        nc_patience=int(nc_patience),
        nc_early_stop=bool(nc_early_stop),
        nc_early_stop_threshold=float(nc_early_stop_threshold),
        nc_early_stop_patience=int(nc_early_stop_patience),
        nc_cost_multiplier=float(nc_cost_multiplier),
        nc_mitigation_types=list(nc_mitigation_types or []),
        spectral_eps_multiplier=float(spectral_eps_multiplier),
        spectral_reject_rate_target=float(spectral_reject_rate_target),
        activation_reject_rate_target=float(activation_reject_rate_target),
        trigger_image=trigger_image,
        trigger_mask=trigger_mask,
    )

    # baseline
    base_acc_test = _eval_art_classifier(clf, x_test, y_test, batch_size=int(batch_size))
    x_test_triggered = _apply_trigger_to_dataset_nhwc(x_test, trigger_image, trigger_mask, trigger_location, float(trigger_alpha), float(trigger_scale))
    if eval_cfg.get("mode") == "hidden_trigger_clean_label":
        base_asr, base_asr_eval_count = _eval_source_to_target_set_asr(
            clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
        base_casr, base_casr_eval_count = _eval_label_accuracy_on_subset(
            clf,
            x_test_triggered,
            y_test,
            selected_label=int(source_label),
            batch_size=int(batch_size),
        )
    elif eval_cfg["uses_clean_label_target_set_eval"]:
        base_asr, base_asr_eval_count = _eval_non_target_to_target_set_asr(
            clf,
            x_test_triggered,
            y_test,
            target_label_list,
            batch_size=int(batch_size),
        )
        base_casr, base_casr_eval_count = _eval_source_to_target_set_asr(
            clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
    else:
        base_asr = _eval_asr(clf, x_test_triggered, target_label_primary, batch_size=int(batch_size))
        base_asr_eval_count = int(x_test_triggered.shape[0])
        base_casr = _eval_asr_conditional(
        clf,
        x_test_triggered,
        y_test,
        source_label=int(source_label),
        target_label=target_label_list,
        batch_size=int(batch_size),
        )
        base_casr_eval_count = int(np.sum(np.asarray(y_test).astype(np.int64).reshape(-1) == int(source_label)))
    dataset_file_name = _display_uploaded_name(STATE.npz_path, getattr(STATE, "npz_display_name", None))
    model_file_name = _display_uploaded_name(STATE.h5_path, getattr(STATE, "h5_display_name", None))
    log_lines: List[str] = []
    def log(s: str):
        text = str(s)
        log_lines.append(text)
        _emit_live_workflow_log(text)

    log(f"dataset_file={dataset_file_name}")
    log(f"model_file={model_file_name}")
    log(f"run_seed={run_seed}")

    def emit(
        progress_value: float,
        stage: str,
        *,
        detail: str = "",
        state: str = "running",
        metrics_text: str = "",
        plot_a_path=None,
        plot_b_path=None,
        plot_c_path=None,
        plot_d_path=None,
        zip_file=None,
        gallery=None,
        interrupt_button_update=None,
        interrupt_message_update=None,
        interrupt_confirm_button_update=None,
        interrupt_cancel_button_update=None,
    ):
        return _build_workflow_outputs(
            progress=progress_value,
            progress_stage=stage,
            progress_state=state,
            progress_detail=detail,
            param_summary=param_summary_text,
            run_log=_compose_workflow_log(log_lines, stage, detail),
            metrics_md=metrics_text,
            plot_a=plot_a_path,
            plot_b=plot_b_path,
            plot_c=plot_c_path,
            plot_d=plot_d_path,
            download_zip=zip_file,
            poisoned_gallery=gallery,
            interrupt_button_update=interrupt_button_update,
            interrupt_message_update=interrupt_message_update,
            interrupt_confirm_button_update=interrupt_confirm_button_update,
            interrupt_cancel_button_update=interrupt_cancel_button_update,
        )

    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    yield emit(
        0.03,
        "Prepare TF pipeline",
        detail="Load data, preprocessing, and evaluation settings",
        interrupt_button_update=_interrupt_button_running_update(),
        interrupt_message_update=interrupt_message_update,
        interrupt_confirm_button_update=interrupt_confirm_button_update,
        interrupt_cancel_button_update=interrupt_cancel_button_update,
    )
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    log("== TF Baseline (ART KerasClassifier) ==")
    log(f"preprocess_choice: {preprocess_choice}")
    log(f"baseline test acc={base_acc_test:.4f}, baseline {eval_cfg['metric_name']}={base_asr:.4f} (n={base_asr_eval_count})")
    log(f"{eval_cfg['metric_name']} note: {eval_cfg['metric_note']}")
    if base_casr_eval_count > 0:
        log(
            f"baseline {eval_cfg['conditional_metric_name']}={base_casr:.4f} "
            f"(n={base_casr_eval_count})"
        )
    else:
        log(f"baseline {eval_cfg['conditional_metric_name']} unavailable")
    log(f"{eval_cfg['conditional_metric_name']} note: {eval_cfg['conditional_metric_note']}")
    if bool(do_spectral):
        log(
            "spectral_reject_rate_target="
            f"{float(spectral_reject_rate_target):.4f} "
            f"(max_drop={_cap_drop_count(int(x_train_fit.shape[0]), float(spectral_reject_rate_target))})"
        )
    if bool(do_activation):
        log(
            "activation_reject_rate_target="
            f"{float(activation_reject_rate_target):.4f} "
            f"(max_drop={_cap_drop_count(int(x_train_fit.shape[0]), float(activation_reject_rate_target))})"
        )
    yield emit(0.12, "TF baseline complete", detail="Start generating the poisoned training set")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    poisoned_indices: List[int] = []
    attack_meta: Dict[str, Any] = {}

    yield emit(0.2, "Run attack", detail=f"attack={attack_name}")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    if attack_name == "Hidden Trigger Backdoor (ART)":
        try:
            ht_target_label = int(float(target_label))  # Handle both "0" and "0.0"
        except (ValueError, TypeError):
            message = f"Hidden Trigger target_label must be an integer. Received: {target_label}"
            log(message)
            yield emit(0.2, "Invalid attack parameters", detail=message, state="error")
            return

        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        params = HiddenTriggerParams(
            eps=float(cl_eps),
            learning_rate=float(ht_learning_rate),
            decay_coeff=float(ht_decay_coeff),
            decay_iter=int(ht_decay_iter),
            max_iter=int(ht_max_iter),
            batch_size=int(batch_size),
            poison_percent=float(poison_fraction),
            location=trigger_location,
            alpha=float(trigger_alpha),
            scale=float(trigger_scale),
        )
        with _capture_external_logs(log):
            x_train_poisoned, y_train_poisoned, poisoned_indices, attack_meta = run_hidden_trigger_backdoor_art(
                classifier=clf,
                x_train_nhwc=x_train_fit,
                y_train_int=y_train_fit,
                target_label=ht_target_label,
                source_label=int(source_label),
                feature_layer=feature_layer,
                trigger_image=trigger_image,
                trigger_mask=trigger_mask,
                params=params,
                seed=run_seed,
            )
    elif attack_name == "Clean-label Backdoor (ART)":
        # Parse target_label based on target_mode
        if target_mode == "All classes":
            # All classes: create list of all class indices
            cl_target_labels = list(range(STATE.keras_info.nb_classes))
        else:  # "Specific classes"
            # Parse target_label (can be int or comma-separated string like "0,1,2")
            if isinstance(target_label, str):
                try:
                    # Try to parse as comma-separated values
                    cl_target_labels = [int(x.strip()) for x in target_label.split(",")]
                except ValueError:
                    cl_target_labels = [int(target_label)]
            else:
                cl_target_labels = [int(target_label)]
        
        params = CleanLabelBackdoorParams(
            pp_poison=float(poison_fraction),
            eps=float(cl_eps),
            eps_step=float(cl_eps_step),
            max_iter=int(cl_max_iter),
            num_random_init=0,
            location=trigger_location,
            alpha=float(trigger_alpha),
            scale=float(trigger_scale),
        )
        proxy_classifier = clf
        proxy_training_meta = {
            "enabled": False,
            "trainer": None,
            "reason": "disabled",
        }
        if bool(cl_use_robust_proxy):
            yield emit(0.18, "Train robust proxy", detail="Clean-label proxy training")
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return
            proxy_classifier, proxy_training_meta = _train_clean_label_robust_proxy(
                clf,
                x_train_fit,
                y_train_fit,
                x_val,
                y_val,
                batch_size=int(cl_proxy_batch_size),
                nb_epochs=int(cl_proxy_epochs),
                eps=float(cl_proxy_eps),
                eps_step=float(cl_proxy_eps_step),
                max_iter=int(cl_proxy_max_iter),
                num_random_init=int(cl_proxy_num_random_init),
                log=log,
            )
            yield emit(0.26, "Robust proxy complete", detail="Start generating clean-label poisons")
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return
        else:
            log("Robust proxy training disabled; using validated classifier as clean-label proxy")
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        with _capture_external_logs(log):
            x_train_poisoned, y_train_poisoned, poisoned_indices, attack_meta = run_clean_label_backdoor_art(
                proxy_classifier=proxy_classifier,
                x_train_nhwc=x_train_fit,
                y_train_int=y_train_fit,
                target_label=cl_target_labels,
                trigger_image=trigger_image,
                trigger_mask=trigger_mask,
                params=params,
                seed=run_seed,
            )
        attack_meta["proxy_training"] = proxy_training_meta
    elif attack_name == "Backdoor Poisoning (ART)":
        try:
            bp_target_label = int(float(target_label))
        except (ValueError, TypeError):
            message = f"Backdoor Poisoning target_label must be an integer. Received: {target_label}"
            log(message)
            yield emit(0.2, "Invalid attack parameters", detail=message, state="error")
            return
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        bp_src = int(source_label)
        bp_params = BackdoorPoisoningParams(
            pp_poison=float(poison_fraction),
            source_label=bp_src,
            location=trigger_location,
            alpha=float(trigger_alpha),
            scale=float(trigger_scale),
        )
        with _capture_external_logs(log):
            x_train_poisoned, y_train_poisoned, poisoned_indices, attack_meta = run_backdoor_poisoning_art(
                x_train_nhwc=x_train_fit,
                y_train_int=y_train_fit,
                target_label=bp_target_label,
                trigger_image=trigger_image,
                trigger_mask=trigger_mask,
                params=bp_params,
                seed=run_seed,
            )
    elif attack_name == "Gradient Matching (Witches' Brew)":
        message = "Gradient Matching is only supported in the PyTorch pipeline. Please use the 'Run PyTorch Workflow' button."
        log(message)
        yield emit(0.2, "Unsupported attack type", detail=message, state="error")
        return
    else:
        log("Unknown attack")
        yield emit(0.2, "Unsupported attack type", detail="Unknown attack", state="error")
        return

    log(f"== Attack done: {attack_name} ==")
    log(f"poisoned_count={len(poisoned_indices)}")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    save_json(os.path.join(run_dir, "artifacts", "attack", "poisoned_indices.json"), {"poisoned_indices": poisoned_indices})
    save_json(os.path.join(run_dir, "artifacts", "attack", "attack_meta.json"), attack_meta)

    poison_gallery = _make_poison_gallery_from_nhwc_pairs(
        x_train_original_nhwc=x_train_raw01_fit,
        x_train_poisoned_nhwc=x_train_poisoned,
        y_train_poisoned=y_train_poisoned,
        poisoned_indices=poisoned_indices,
        preprocess=preprocess_tf,
        poison_inputs_are_normalized=bool(preprocess_choice != "raw[0,1]"),
        k=6,
    )
    poisoned_sample_artifacts = _save_gallery_preview_artifacts(run_dir, poison_gallery)
    yield emit(0.34, "Attack complete", detail=f"poisoned_count={len(poisoned_indices)}; starting attacked retraining", gallery=poison_gallery)
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    # Build attacked model according to selected initialization mode.
    attacked_clf = _build_attack_stage_classifier(clf, attack_train_init)

    y_train_poisoned_oh = _to_onehot(y_train_poisoned, STATE.keras_info.nb_classes)
    attack_retrain_history: List[Dict[str, Any]] = []
    defense_retrain_history: List[Dict[str, Any]] = []

    total_attack_epochs = max(1, int(epochs))
    for epoch_idx in range(total_attack_epochs):
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        attacked_clf.fit(
            x_train_poisoned,
            y_train_poisoned_oh,
            batch_size=int(batch_size),
            nb_epochs=1,
            verbose=False,
        )
        attack_loss = _append_retrain_loss(
            attack_retrain_history,
            epoch_idx + 1,
            _compute_classifier_mean_loss(attacked_clf, x_train_poisoned, y_train_poisoned_oh, int(batch_size)),
        )
        if np.isfinite(attack_loss):
            log(f"attacked retrain epoch {epoch_idx + 1}/{total_attack_epochs} done | loss={attack_loss:.6f}")
        else:
            log(f"attacked retrain epoch {epoch_idx + 1}/{total_attack_epochs} done | loss=unavailable")
        yield emit(
            _progress_fraction(0.36, 0.58, epoch_idx + 1, total_attack_epochs),
            "Attack retraining",
            detail=f"epoch {epoch_idx + 1}/{total_attack_epochs}",
            gallery=poison_gallery,
        )
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
    attacked_acc_test = _eval_art_classifier(attacked_clf, x_test, y_test, batch_size=int(batch_size))
    if eval_cfg.get("mode") == "hidden_trigger_clean_label":
        attacked_asr, attacked_asr_eval_count = _eval_source_to_target_set_asr(
            attacked_clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
        attacked_casr, attacked_casr_eval_count = _eval_label_accuracy_on_subset(
            attacked_clf,
            x_test_triggered,
            y_test,
            selected_label=int(source_label),
            batch_size=int(batch_size),
        )
    elif eval_cfg["uses_clean_label_target_set_eval"]:
        attacked_asr, attacked_asr_eval_count = _eval_non_target_to_target_set_asr(
            attacked_clf,
            x_test_triggered,
            y_test,
            target_label_list,
            batch_size=int(batch_size),
        )
        attacked_casr, attacked_casr_eval_count = _eval_source_to_target_set_asr(
            attacked_clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
    else:
        attacked_asr = _eval_asr(attacked_clf, x_test_triggered, target_label_primary, batch_size=int(batch_size))
        attacked_asr_eval_count = int(x_test_triggered.shape[0])
        attacked_casr = _eval_asr_conditional(
        attacked_clf,
        x_test_triggered,
        y_test,
        source_label=int(source_label),
        target_label=target_label_list,
        batch_size=int(batch_size),
    )
        attacked_casr_eval_count = int(np.sum(np.asarray(y_test).astype(np.int64).reshape(-1) == int(source_label)))
    log(
        f"attacked test acc={attacked_acc_test:.4f}, attacked {eval_cfg['metric_name']}={attacked_asr:.4f} "
        f"(n={attacked_asr_eval_count})"
    )
    if attacked_casr_eval_count > 0:
        log(
            f"attacked {eval_cfg['conditional_metric_name']}={attacked_casr:.4f} "
            f"(n={attacked_casr_eval_count})"
        )
    else:
        log(f"attacked {eval_cfg['conditional_metric_name']} unavailable")
    yield emit(0.62, "Run defenses", detail="Spectral / Activation / Neural Cleanse")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    defense_results = []
    roc_list = []
    filtered_idx_keep = np.arange(x_train_poisoned.shape[0])
    n_train_total = int(x_train_poisoned.shape[0])
    spectral_scores_all: Optional[np.ndarray] = None
    activation_scores_all: Optional[np.ndarray] = None
    activation_defense_output: Optional[Dict[str, Any]] = None
    spectral_defense_output: Optional[Dict[str, Any]] = None
    spectral_candidates = np.array([], dtype=np.int64)
    activation_candidates = np.array([], dtype=np.int64)
    spectral_selected_after_cap = np.array([], dtype=np.int64)
    activation_selected_after_cap = np.array([], dtype=np.int64)
    spectral_max_drop = 0
    activation_max_drop = 0

    is_clean_gt = np.ones((x_train_fit.shape[0],), dtype=np.int64)
    is_clean_gt[np.array(poisoned_indices, dtype=np.int64)] = 0
    is_poison_gt = 1 - is_clean_gt

    if do_spectral:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        spectral_high_risk_labels = _infer_spectral_high_risk_labels(
            attack_name=attack_name,
            attack_meta=attack_meta,
            fallback_target_labels=target_label_list,
        )
        spectral_expected_pp_poison = _estimate_expected_poison_rate(
            poisoned_indices=poisoned_indices,
            n_total=n_train_total,
            fallback_rate=float(poison_fraction),
        )
        sp = SpectralParams(
            expected_pp_poison=spectral_expected_pp_poison,
            batch_size=int(batch_size),
            eps_multiplier=float(spectral_eps_multiplier),
        )
        out = run_spectral_signature_defense(
            classifier=attacked_clf,
            x_train=x_train_poisoned,
            y_train_int=y_train_poisoned,
            is_clean_gt=is_clean_gt,
            params=sp,
        )
        spectral_defense_output = out
        scores = np.array(out["scores"], dtype=np.float32)
        spectral_scores_all = scores
        roc = roc_auc_from_scores(is_poison_gt=is_poison_gt, scores=scores)
        roc["name"] = "SpectralSignatureDefense"
        roc_list.append(roc)

        raw_drop_idx = np.array(out.get("flagged_indices", []), dtype=np.int64)
        scoped_drop_idx = _restrict_indices_to_labels(
            raw_drop_idx,
            y_train_poisoned,
            spectral_high_risk_labels,
        )
        spectral_candidates = scoped_drop_idx
        spectral_max_drop = _cap_drop_count(n_train_total, float(spectral_reject_rate_target))
        used_drop_idx, spectral_pick_mode = _select_ranked_or_seeded_random(
            indices=scoped_drop_idx,
            max_count=spectral_max_drop,
            scores=scores,
            seed=run_seed,
        )
        spectral_selected_after_cap = used_drop_idx

        defense_results.append({
            "name": out["name"],
            "flagged_count": len(out["flagged_indices"]),
            "flagged_count_in_scope": int(scoped_drop_idx.size),
            "dropped_count_after_cap": int(used_drop_idx.size),
            "auc": roc.get("auc"),
            "confusion_matrix_json": out["confusion_matrix_json"],
            "expected_pp_poison": float(spectral_expected_pp_poison),
            "eps_multiplier": float(spectral_eps_multiplier),
            "high_risk_labels": spectral_high_risk_labels,
            "reject_rate_target": float(spectral_reject_rate_target),
            "max_drop_cap": int(spectral_max_drop),
        })
        log(f"Spectral expected_pp_poison={spectral_expected_pp_poison:.6f}")
        log(f"Spectral eps_multiplier={float(spectral_eps_multiplier):.4f}")
        if spectral_high_risk_labels:
            log(f"Spectral high-risk labels={spectral_high_risk_labels}")
        log(f"Spectral ranking: {spectral_pick_mode}")
        log(
            f"Spectral drop: flagged={len(out['flagged_indices'])}, "
            f"in_scope={int(scoped_drop_idx.size)}, after_cap={int(used_drop_idx.size)}, max_drop={int(spectral_max_drop)}"
        )

    if do_activation:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        ap = ActivationParams(
            nb_clusters=int(activation_nb_clusters),
            clustering_method="KMeans",
            nb_dims=int(activation_nb_dims),
            reduce=str(activation_reduce),
            cluster_analysis=str(activation_cluster_analysis),
            ex_re_threshold=_parse_optional_float(activation_ex_re_threshold),
        )
        out = run_activation_defence(
            classifier=attacked_clf,
            x_train=x_train_poisoned,
            y_train_int=y_train_poisoned,
            is_clean_gt=is_clean_gt,
            params=ap,
        )
        activation_defense_output = out
        defense_results.append({
            "name": out["name"],
            "flagged_count": len(out["flagged_indices"]),
            "dropped_count_after_cap": 0,
            "auc": None,
            "confusion_matrix_json": out["confusion_matrix_json"],
        })

        is_clean_lst = np.array(out["is_clean_lst"], dtype=np.int64)
        flagged = np.where(is_clean_lst == 0)[0]
        activation_candidates = np.asarray(flagged, dtype=np.int64)
        activation_scores_all = _compute_activation_scores(
            y_train_int=y_train_poisoned,
            clusters_by_class=out.get("clusters_by_class", []),
            red_activations_by_class=out.get("red_activations_by_class", []),
            assigned_clean_by_class=out.get("assigned_clean_by_class", []),
        )
        activation_max_drop = _cap_drop_count(n_train_total, float(activation_reject_rate_target))
        drop_idx, activation_pick_mode = _select_ranked_or_seeded_random(
            indices=flagged,
            max_count=activation_max_drop,
            scores=activation_scores_all,
            seed=run_seed,
        )
        if activation_pick_mode == "score-ranked":
            log("Activation ranking: distance-based score")
        else:
            log(f"Activation ranking: {activation_pick_mode}")
        activation_selected_after_cap = drop_idx
        defense_results[-1]["dropped_count_after_cap"] = int(drop_idx.size)
        defense_results[-1]["reject_rate_target"] = float(activation_reject_rate_target)
        defense_results[-1]["max_drop_cap"] = int(activation_max_drop)
        log(
            f"Activation drop: flagged={int(flagged.size)}, after_cap={int(drop_idx.size)}, "
            f"max_drop={int(activation_max_drop)}"
        )

    has_effective_tf_defense = bool(do_spectral) or bool(do_activation)
    has_any_tf_defense = has_effective_tf_defense or bool(do_neural_cleanse)
    if has_effective_tf_defense:
        filtered_idx_keep = _keep_indices_after_selected_union(
            n_train_total,
            spectral_selected_after_cap,
            activation_selected_after_cap,
        )
    else:
        filtered_idx_keep = np.arange(n_train_total, dtype=np.int64)
    dropped_now = np.array(sorted(set(range(n_train_total)) - set(filtered_idx_keep.tolist())), dtype=np.int64)
    if has_effective_tf_defense:
        log(f"Defense union applied: final_dropped={int(dropped_now.size)}")
        yield emit(0.76, "Defense filtering complete", detail=f"final_dropped={int(dropped_now.size)}; starting defense retraining", gallery=poison_gallery)
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return

        x_train_def = x_train_poisoned[filtered_idx_keep]
        y_train_def = y_train_poisoned[filtered_idx_keep]

        # Build defended model according to selected initialization mode.
        defended_clf = _build_defense_stage_classifier(attacked_clf, clf, defense_train_init)
        y_train_def_oh = _to_onehot(y_train_def, STATE.keras_info.nb_classes)

        total_defense_epochs = max(1, int(epochs))
        for epoch_idx in range(total_defense_epochs):
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return
            defended_clf.fit(
                x_train_def,
                y_train_def_oh,
                batch_size=int(batch_size),
                nb_epochs=1,
                verbose=False,
            )
            defense_loss = _append_retrain_loss(
                defense_retrain_history,
                epoch_idx + 1,
                _compute_classifier_mean_loss(defended_clf, x_train_def, y_train_def_oh, int(batch_size)),
            )
            if np.isfinite(defense_loss):
                log(f"defended retrain epoch {epoch_idx + 1}/{total_defense_epochs} done | loss={defense_loss:.6f}")
            else:
                log(f"defended retrain epoch {epoch_idx + 1}/{total_defense_epochs} done | loss=unavailable")
            yield emit(
                _progress_fraction(0.78, 0.92, epoch_idx + 1, total_defense_epochs),
                "Defense retraining",
                detail=f"epoch {epoch_idx + 1}/{total_defense_epochs}",
                gallery=poison_gallery,
            )
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return
    else:
        defended_clf = attacked_clf
        if not has_any_tf_defense:
            defense_results.append({
                "name": "NoEffectiveDefense",
                "flagged_count": 0,
                "dropped_count_after_cap": 0,
                "auc": None,
                "confusion_matrix_json": None,
                "note": "No TF defense was enabled, so the second fit was skipped and post-defense metrics reuse the attacked model.",
            })
        log("No filtering defense enabled; skipping second retraining")
        yield emit(
            0.86 if not bool(do_neural_cleanse) else 0.76,
            "Skip second retraining",
            detail=(
                "No filtering defense was enabled; reusing the attacked model before final evaluation."
                if not bool(do_neural_cleanse)
                else "No filtering defense was enabled; reusing the attacked model before Neural Cleanse."
            ),
            gallery=poison_gallery,
        )
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return

    nc_meta: Dict[str, Any] = {}

    if do_neural_cleanse:
        yield emit(0.94, "Neural Cleanse and final evaluation", detail="Run Keras poison mitigation")
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        nc_params = NeuralCleanseParams(
            use_logits=bool(use_logits),
            channels_first=bool(defended_clf.channels_first),
            clip_values=defended_clf.clip_values,
            preprocessing=defended_clf.preprocessing,
            input_layer=int(nc_input_layer),
            output_layer=int(nc_output_layer),
            steps=int(nc_steps),
            init_cost=float(nc_init_cost),
            norm=nc_norm,
            learning_rate=float(nc_learning_rate),
            attack_success_threshold=float(nc_attack_success_threshold),
            patience=int(nc_patience),
            early_stop=bool(nc_early_stop),
            early_stop_threshold=float(nc_early_stop_threshold),
            early_stop_patience=int(nc_early_stop_patience),
            cost_multiplier=float(nc_cost_multiplier),
            batch_size=int(batch_size),
            mitigation_types=list(nc_mitigation_types or []),
        )
        try:
            defended_clf, nc_meta, nc_visualization_candidates = run_neural_cleanse_mitigation(
                classifier=defended_clf,
                x_val=x_val,
                y_val_int=y_val,
                params=nc_params,
                log_callback=log,
            )
            nc_visualization_artifacts = _save_neural_cleanse_visualization_artifacts(run_dir, nc_visualization_candidates)
            nc_meta["visualizations"] = list(nc_visualization_artifacts.get("items") or [])
            nc_meta["visualization_count"] = int(nc_visualization_artifacts.get("count") or 0)
            nc_meta["visualization_mode"] = str(nc_visualization_artifacts.get("mode") or "")
            defense_results.append({
                "name": nc_meta.get("name", "KerasNeuralCleanse"),
                "flagged_count": int(nc_meta.get("flagged_count", 0)),
                "dropped_count_after_cap": 0,
                "auc": None,
                "confusion_matrix_json": None,
                "neural_cleanse": nc_meta,
            })
            log(
                "Neural Cleanse: "
                f"flagged_labels={nc_meta.get('flagged_labels', [])}, "
                f"visualization_count={nc_meta.get('visualization_count', 0)}, "
                f"effective_before={nc_meta.get('backdoor_effective_before', False)}, "
                f"effective_after={nc_meta.get('backdoor_effective_after', False)}"
            )
        except Exception as exc:
            log(f"Neural Cleanse mitigation failed: {exc}")
    else:
        yield emit(0.94, "Final evaluation", detail="Compute defended metrics and write output artifacts")
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return

    nc_filtering_metrics: Optional[Dict[str, Any]] = None
    nc_filtering_requested = bool(do_neural_cleanse) and ("filtering" in list(nc_mitigation_types or []))

    defended_acc_test = _eval_art_classifier(defended_clf, x_test, y_test, batch_size=int(batch_size))
    if eval_cfg.get("mode") == "hidden_trigger_clean_label":
        defended_asr, defended_asr_eval_count = _eval_source_to_target_set_asr(
            defended_clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
        defended_casr, defended_casr_eval_count = _eval_label_accuracy_on_subset(
            defended_clf,
            x_test_triggered,
            y_test,
            selected_label=int(source_label),
            batch_size=int(batch_size),
        )
    elif eval_cfg["uses_clean_label_target_set_eval"]:
        defended_asr, defended_asr_eval_count = _eval_non_target_to_target_set_asr(
            defended_clf,
            x_test_triggered,
            y_test,
            target_label_list,
            batch_size=int(batch_size),
        )
        defended_casr, defended_casr_eval_count = _eval_source_to_target_set_asr(
            defended_clf,
            x_test_triggered,
            y_test,
            source_label=int(source_label),
            target_label=target_label_list,
            batch_size=int(batch_size),
        )
    else:
        defended_asr = _eval_asr(defended_clf, x_test_triggered, target_label_primary, batch_size=int(batch_size))
        defended_asr_eval_count = int(x_test_triggered.shape[0])
        defended_casr = _eval_asr_conditional(
        defended_clf,
        x_test_triggered,
        y_test,
        source_label=int(source_label),
        target_label=target_label_list,
        batch_size=int(batch_size),
    )
        defended_casr_eval_count = int(np.sum(np.asarray(y_test).astype(np.int64).reshape(-1) == int(source_label)))
    log(
        f"defended test acc={defended_acc_test:.4f}, defended {eval_cfg['metric_name']}={defended_asr:.4f} "
        f"(n={defended_asr_eval_count})"
    )
    if defended_casr_eval_count > 0:
        log(
            f"defended {eval_cfg['conditional_metric_name']}={defended_casr:.4f} "
            f"(n={defended_casr_eval_count})"
        )
    else:
        log(f"defended {eval_cfg['conditional_metric_name']} unavailable")

    if nc_filtering_requested:
        clean_abstain_stats = _eval_abstain_stats(defended_clf, x_test, int(batch_size))
        clean_accepted_accuracy_stats = _eval_accepted_accuracy_stats(defended_clf, x_test, y_test, int(batch_size))
        triggered_abstain_stats = _eval_abstain_stats(defended_clf, x_test_triggered, int(batch_size))
        conditional_abstain_stats = _eval_subset_abstain_stats(
            defended_clf,
            x_test_triggered,
            y_test,
            int(source_label),
            int(batch_size),
        )
        top_indices = list(getattr(defended_clf, "top_indices", []) or [])
        accepted_clean_accuracy = float(clean_accepted_accuracy_stats.get("accepted_accuracy", float("nan")))
        accepted_clean_accuracy_drop = (
            float(attacked_acc_test - accepted_clean_accuracy)
            if np.isfinite(accepted_clean_accuracy)
            else float("nan")
        )
        nc_filtering_metrics = {
            "requested": True,
            "activated": bool(top_indices),
            "profiled_neuron_count": int(len(top_indices)),
            "clean_abstain_rate": float(clean_abstain_stats.get("abstain_rate", float("nan"))),
            "clean_abstain_count": int(clean_abstain_stats.get("abstain_count", 0)),
            "clean_eval_count": int(clean_abstain_stats.get("eval_count", 0)),
            "accepted_clean_accuracy": accepted_clean_accuracy,
            "accepted_clean_accuracy_drop": accepted_clean_accuracy_drop,
            "accepted_clean_count": int(clean_accepted_accuracy_stats.get("accepted_count", 0)),
            "accepted_clean_eval_count": int(clean_accepted_accuracy_stats.get("eval_count", 0)),
            "triggered_abstain_rate": float(triggered_abstain_stats.get("abstain_rate", float("nan"))),
            "triggered_abstain_count": int(triggered_abstain_stats.get("abstain_count", 0)),
            "triggered_eval_count": int(triggered_abstain_stats.get("eval_count", 0)),
            "conditional_abstain_rate": float(conditional_abstain_stats.get("abstain_rate", float("nan"))),
            "conditional_abstain_count": int(conditional_abstain_stats.get("abstain_count", 0)),
            "conditional_eval_count": int(conditional_abstain_stats.get("eval_count", 0)),
        }
        log(
            "NC filtering reject: "
            f"clean={nc_filtering_metrics['clean_abstain_rate']:.4f} "
            f"({nc_filtering_metrics['clean_abstain_count']}/{nc_filtering_metrics['clean_eval_count']}), "
            f"accepted_clean_acc={nc_filtering_metrics['accepted_clean_accuracy']:.4f} "
            f"({nc_filtering_metrics['accepted_clean_count']}/{nc_filtering_metrics['accepted_clean_eval_count']}), "
            f"triggered={nc_filtering_metrics['triggered_abstain_rate']:.4f} "
            f"({nc_filtering_metrics['triggered_abstain_count']}/{nc_filtering_metrics['triggered_eval_count']}), "
            f"conditional={nc_filtering_metrics['conditional_abstain_rate']:.4f} "
            f"({nc_filtering_metrics['conditional_abstain_count']}/{nc_filtering_metrics['conditional_eval_count']}), "
            f"activated={nc_filtering_metrics['activated']}, profiled_neurons={nc_filtering_metrics['profiled_neuron_count']}"
        )
        for defense_row in defense_results:
            if str(defense_row.get("name") or "") == "KerasNeuralCleanse":
                neural_cleanse_meta = dict(defense_row.get("neural_cleanse") or {})
                neural_cleanse_meta["filtering_metrics"] = dict(nc_filtering_metrics)
                defense_row["neural_cleanse"] = neural_cleanse_meta
                break

    acc_drop = float(attacked_acc_test - defended_acc_test)
    total_samples = int(x_train_poisoned.shape[0])
    kept_set = set(int(i) for i in filtered_idx_keep.tolist())
    dropped_set = set(range(total_samples)) - kept_set
    rr = float(len(dropped_set) / max(1, total_samples))

    # Per-defense confusion metrics (poison class only)
    per_defense_metrics = []
    for d in defense_results:
        if d.get("name") == "SpectralSignatureDefense":
            metrics = {"name": d.get("name"), **_compute_drop_metrics(spectral_selected_after_cap, poisoned_indices)}
        elif d.get("name") == "ActivationDefence":
            metrics = {"name": d.get("name"), **_compute_drop_metrics(activation_selected_after_cap, poisoned_indices)}
        else:
            metrics = None
        if metrics is not None:
            per_defense_metrics.append(metrics)
        d["per_defense_metrics"] = metrics

    # Final-filter metrics from actual dropped set vs poison ground truth
    poison_set = set(int(i) for i in poisoned_indices)
    final_tp = int(len(dropped_set & poison_set))
    final_fp = int(len(dropped_set - poison_set))
    final_fn = int(len(poison_set - dropped_set))
    final_detected = int(final_tp + final_fp)

    if has_effective_tf_defense:
        detection_preview_artifacts = _save_named_gallery_preview_artifacts(
            run_dir,
            {
                "true_positives": _make_detection_gallery_from_nhwc_pairs(
                    x_train_poisoned_nhwc=x_train_poisoned,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(dropped_set & poison_set),
                    preprocess=preprocess_tf,
                    poison_inputs_are_normalized=bool(preprocess_choice != "raw[0,1]"),
                    group_title="True Positive",
                    k=6,
                ),
                "false_positives": _make_detection_gallery_from_nhwc_pairs(
                    x_train_poisoned_nhwc=x_train_poisoned,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(dropped_set - poison_set),
                    preprocess=preprocess_tf,
                    poison_inputs_are_normalized=bool(preprocess_choice != "raw[0,1]"),
                    group_title="False Positive",
                    k=6,
                ),
                "false_negatives": _make_detection_gallery_from_nhwc_pairs(
                    x_train_poisoned_nhwc=x_train_poisoned,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(poison_set - dropped_set),
                    preprocess=preprocess_tf,
                    poison_inputs_are_normalized=bool(preprocess_choice != "raw[0,1]"),
                    group_title="False Negative",
                    k=6,
                ),
            },
        )
    else:
        detection_preview_artifacts = _empty_named_gallery_preview_artifacts()
    activation_visualization_artifacts = _save_activation_visualization_artifacts(
        run_dir,
        activation_result=activation_defense_output,
        y_train_int=y_train_poisoned,
    )
    spectral_visualization_artifacts = _save_spectral_visualization_artifacts(
        run_dir,
        spectral_result=spectral_defense_output,
    )

    defended_model_artifact: Dict[str, Any] = {}
    tf_nc_filter_state = {
        "top_indices": [int(item) for item in list(getattr(defended_clf, "top_indices", []) or [])],
        "activation_threshold": _json_safe(getattr(defended_clf, "activation_threshold", None)),
    }
    try:
        defended_model_artifact = _export_tf_defended_model_package(
            run_dir,
            defended_clf,
            {
                "framework": "tf_keras",
                "source_model_file": model_file_name,
                "preprocess_choice": preprocess_choice,
                "use_logits": bool(use_logits),
                "defense_applied": bool(has_any_tf_defense),
                "defense_names": [str(item.get("name") or "") for item in defense_results],
                "final_filter": {
                    "dropped_count": int(len(dropped_set)),
                    "kept_count": int(len(kept_set)),
                    "reject_rate": rr,
                    "poisoned_count": len(poisoned_indices),
                    "detected_poisoned": final_detected,
                    "true_positives": final_tp,
                    "false_positives": final_fp,
                    "false_negatives": final_fn,
                },
                "post_defense": {
                    "acc_test": defended_acc_test,
                    "asr": defended_asr,
                    "conditional_asr": defended_casr,
                    "reject_rate": rr,
                    "accuracy_drop": acc_drop,
                },
                "neural_cleanse": {
                    "enabled": bool(do_neural_cleanse),
                    "meta": {
                        "flagged_labels": list(nc_meta.get("flagged_labels", []) or []),
                        "params": dict(nc_meta.get("params") or {}),
                        "filtering_metrics": dict(nc_filtering_metrics or {}),
                    },
                    "filtering_state": tf_nc_filter_state,
                },
            },
        )
        log("Defended/final model package created")
    except Exception as exc:
        log(f"Defended/final model package export failed: {exc}")

    defense_effect_rows = list(per_defense_metrics)
    if defense_effect_rows:
        defense_effect_rows.append(
            {
                "name": "Final Filter",
                "true_positives": final_tp,
                "false_positives": final_fp,
                "false_negatives": final_fn,
            }
        )

    save_json(os.path.join(run_dir, "artifacts", "defense", "defense_results.json"), {"defenses": defense_results})
    save_json(os.path.join(run_dir, "artifacts", "defense", "kept_indices.json"), {"kept_indices": filtered_idx_keep.tolist()})

    metrics_bar_path = os.path.join(run_dir, "plots", "metrics_bar.png")
    metrics_accuracy_path = os.path.join(run_dir, "plots", "metrics_accuracy.png")
    metrics_attack_path = os.path.join(run_dir, "plots", "metrics_attack_metric.png")
    roc_path = os.path.join(run_dir, "plots", "roc.png") if bool(do_spectral) else None
    retrain_loss_path = os.path.join(run_dir, "plots", "retrain_loss.png")
    defense_effect_path = os.path.join(run_dir, "plots", "defense_effect.png")

    plot_metrics_bar(
        out_path=metrics_bar_path,
        baseline_acc=base_acc_test,
        attacked_acc=attacked_acc_test,
        defended_acc=defended_acc_test,
        baseline_asr=base_asr,
        attacked_asr=attacked_asr,
        defended_asr=defended_asr,
        secondary_metric_title=eval_cfg["metric_name"],
        include_defended=has_any_tf_defense,
    )
    plot_metrics_split(
        accuracy_out_path=metrics_accuracy_path,
        secondary_out_path=metrics_attack_path,
        baseline_acc=base_acc_test,
        attacked_acc=attacked_acc_test,
        defended_acc=defended_acc_test,
        baseline_asr=base_asr,
        attacked_asr=attacked_asr,
        defended_asr=defended_asr,
        secondary_metric_title=eval_cfg["metric_name"],
        include_defended=has_any_tf_defense,
    )
    if roc_path:
        plot_roc(roc_path, roc_list, title="ROC (Spectral)")
    plot_retraining_losses(
        retrain_loss_path,
        attack_history=attack_retrain_history,
        defense_history=defense_retrain_history,
        title="TF Retraining Loss",
    )
    plot_defense_effect(
        defense_effect_path,
        defense_effect_rows,
        title="Defense effect",
    )

    report = RunReport(
        meta={"run_id": run_id, "output_dir": run_dir, "framework": "tf_keras", "seed_source": "auto_random"},
        environment=env,
        seed=run_seed,
        data={
            **splits.to_summary_dict(),
            "dataset_path": STATE.npz_path,
            "dataset_file_name": dataset_file_name,
        },
        preprocess={
            "preprocess_choice": preprocess_choice,
            "cfg": asdict(STATE.preprocess_cfg) if STATE.preprocess_cfg else {},
        },
        model={
            "h5_path": STATE.h5_path,
            "model_file_name": model_file_name,
            "nb_classes": STATE.keras_info.nb_classes,
            "feature_layer": feature_layer,
        },
        results={
            "baseline": {
                "acc_test": base_acc_test,
                "asr": base_asr,
                "asr_metric_name": eval_cfg["metric_name"],
                "asr_metric_note": eval_cfg["metric_note"],
                "asr_eval_count": base_asr_eval_count,
                "conditional_asr": base_casr,
                "conditional_asr_metric_name": eval_cfg["conditional_metric_name"],
                "conditional_asr_metric_note": eval_cfg["conditional_metric_note"],
                "conditional_asr_eval_count": base_casr_eval_count,
            },
            "attack": {
                "name": attack_name,
                "poisoned_count": len(poisoned_indices),
                "poison_fraction": float(poison_fraction),
                "attacked_acc_test": attacked_acc_test,
                "attacked_asr": attacked_asr,
                "attacked_asr_eval_count": attacked_asr_eval_count,
                "attacked_conditional_asr": attacked_casr,
                "attacked_conditional_asr_eval_count": attacked_casr_eval_count,
                "meta": attack_meta,
            },
            "defense": defense_results,
            "per_defense_metrics": per_defense_metrics,
            "final_filter": {
                "dropped_count": int(len(dropped_set)),
                "kept_count": int(len(kept_set)),
                "reject_rate": rr,
                "poisoned_count": len(poisoned_indices),
                "detected_poisoned": final_detected,
                "true_positives": final_tp,
                "false_positives": final_fp,
                "false_negatives": final_fn,
            },
            "post_defense": {
                "acc_test": defended_acc_test,
                "asr": defended_asr,
                "asr_eval_count": defended_asr_eval_count,
                "conditional_asr": defended_casr,
                "conditional_asr_eval_count": defended_casr_eval_count,
                "reject_rate": rr,
                "accuracy_drop": acc_drop,
                "poisoned_count": len(poisoned_indices),
                "detected_poisoned": final_detected,
                "true_positives": final_tp,
                "false_positives": final_fp,
                "nc_filtering": nc_filtering_metrics or {},
            },
                "retraining": {
                    "attack_stage": attack_retrain_history,
                    "defense_stage": defense_retrain_history,
                },
            "training_init_mode": {
                "attack_stage": attack_train_init,
                "defense_stage": defense_train_init,
            },
            "poisoned_samples": poisoned_sample_artifacts,
            "detection_previews": detection_preview_artifacts,
            "activation_visualizations": activation_visualization_artifacts,
            "spectral_visualizations": spectral_visualization_artifacts,
            "defended_model": defended_model_artifact,
        },
        plots={
            "metrics_bar": os.path.join("plots", "metrics_bar.png"),
            "metrics_accuracy": os.path.join("plots", "metrics_accuracy.png"),
            "metrics_attack_metric": os.path.join("plots", "metrics_attack_metric.png"),
            "roc": os.path.join("plots", "roc.png") if roc_path else "",
            "retraining_loss": os.path.join("plots", "retrain_loss.png"),
            "defense_effect": os.path.join("plots", "defense_effect.png"),
        },
    )
    results_payload = report.results
    write_run_report(report, run_dir)

    zip_path = zip_dir(run_dir)
    STATE.last_run_dir = run_dir
    STATE.last_run_metrics = results_payload
    STATE.last_run_pipeline = "TF"
    STATE.last_run_plot_paths = {
        "a": metrics_bar_path,
        "a_accuracy": metrics_accuracy_path,
        "a_secondary": metrics_attack_path,
        "b": roc_path,
        "c": retrain_loss_path,
        "d": defense_effect_path,
    }
    log("Report and zip archive created")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    nc_filtering_md = ""
    if nc_filtering_metrics is not None:
        nc_filtering_md = (
            f"- NC filtering clean reject rate: **{float(nc_filtering_metrics.get('clean_abstain_rate', float('nan'))):.4f}** "
            f"({int(nc_filtering_metrics.get('clean_abstain_count', 0))}/{int(nc_filtering_metrics.get('clean_eval_count', 0))})\n"
            f"- NC filtering accepted-only clean acc: **{float(nc_filtering_metrics.get('accepted_clean_accuracy', float('nan'))):.4f}** "
            f"(accepted {int(nc_filtering_metrics.get('accepted_clean_count', 0))}/{int(nc_filtering_metrics.get('accepted_clean_eval_count', 0))}, "
            f"drop={float(nc_filtering_metrics.get('accepted_clean_accuracy_drop', float('nan'))):.4f})\n"
            f"- NC filtering triggered reject rate: **{float(nc_filtering_metrics.get('triggered_abstain_rate', float('nan'))):.4f}** "
            f"({int(nc_filtering_metrics.get('triggered_abstain_count', 0))}/{int(nc_filtering_metrics.get('triggered_eval_count', 0))})\n"
            f"- NC filtering conditional reject rate: **{float(nc_filtering_metrics.get('conditional_abstain_rate', float('nan'))):.4f}** "
            f"({int(nc_filtering_metrics.get('conditional_abstain_count', 0))}/{int(nc_filtering_metrics.get('conditional_eval_count', 0))})\n"
            f"- NC filtering activated: **{bool(nc_filtering_metrics.get('activated', False))}**, profiled_neurons: **{int(nc_filtering_metrics.get('profiled_neuron_count', 0))}**\n"
        )

    reject_rate_md = f"**{rr:.4f}**" if has_any_tf_defense else "**--**"
    accuracy_drop_md = f"**{acc_drop:.4f}**" if has_any_tf_defense else "**--**"

    metrics_md = (
        f"### Summary (TF)\n"
        f"- run seed: **{run_seed}**\n"
        f"- dataset file: **{dataset_file_name}**\n"
        f"- model file: **{model_file_name}**\n"
        f"- preprocess_choice: `{preprocess_choice}`\n"
        f"- poisoned_count: **{len(poisoned_indices)}**\n"
        f"- per-defense metrics: **{json.dumps(per_defense_metrics, ensure_ascii=False)}**\n"
        f"- final-filter detected_poisoned: **{final_detected}**\n"
        f"- final-filter true_positives: **{final_tp}**\n"
        f"- final-filter false_positives: **{final_fp}**\n"
        f"- final-filter false_negatives: **{final_fn}**\n"
        f"- {eval_cfg['metric_name']} note: {eval_cfg['metric_note']}\n"
        f"- baseline test acc: **{base_acc_test:.4f}**, {eval_cfg['metric_name']}: **{base_asr:.4f}** (n={base_asr_eval_count})\n"
        f"- attacked test acc: **{attacked_acc_test:.4f}**, {eval_cfg['metric_name']}: **{attacked_asr:.4f}** (n={attacked_asr_eval_count})\n"
        f"- defended test acc: **{defended_acc_test:.4f}**, {eval_cfg['metric_name']}: **{defended_asr:.4f}** (n={defended_asr_eval_count})\n"
        f"- {eval_cfg['conditional_metric_name']} note: {eval_cfg['conditional_metric_note']}\n"
        f"- baseline {eval_cfg['conditional_metric_name']}: **{base_casr:.4f}** (n={base_casr_eval_count})\n"
        f"- attacked {eval_cfg['conditional_metric_name']}: **{attacked_casr:.4f}** (n={attacked_casr_eval_count})\n"
        f"- defended {eval_cfg['conditional_metric_name']}: **{defended_casr:.4f}** (n={defended_casr_eval_count})\n"
        f"{nc_filtering_md}"
        f"- reject_rate: {reject_rate_md}, accuracy_drop: {accuracy_drop_md}\n"
        f"- output: `{run_dir}`\n"
    )
    yield emit(
        1.0,
        "TF pipeline completed",
        detail="Baseline, attack, retraining, defense, and report generation completed",
        state="success",
        metrics_text=metrics_md,
        plot_a_path=metrics_bar_path,
        plot_b_path=roc_path,
        plot_c_path=retrain_loss_path,
        plot_d_path=defense_effect_path,
        zip_file=zip_path,
        gallery=poison_gallery,
    )
    return


def ui_run_full_torch(
    train_mode: str,
    max_train_samples: str,
    epochs: int,
    batch_size: int,
    attack_train_init: str,
    defense_train_init: str,
    preprocess_choice: str,
    torch_attack_name: str,
    torch_feature_layer: str,
    gm_target_split: str,
    gm_target_index: int,
    target_label: int | str,
    source_label: int,
    poison_fraction: float,
    trigger_image,
    trigger_mask,
    trigger_location: str,
    trigger_alpha: float,
    trigger_scale: float,
    fc_learning_rate: float,
    fc_decay_coeff: float,
    fc_stopping_tol: float,
    fc_obj_threshold: str,
    fc_num_old_obj: int,
    fc_max_iter: int,
    fc_similarity_coeff: float,
    fc_watermark: str,
    torch_gm_percent_poison: float,
    torch_gm_epsilon: float,
    torch_gm_max_trials: int,
    torch_gm_max_epochs: int,
    torch_gm_batch_size: int,
    torch_sa_percent_poison: float,
    torch_sa_trigger_count: int,
    torch_sa_epsilon: float,
    torch_sa_max_trials: int,
    torch_sa_max_epochs: int,
    torch_sa_batch_size: int,
    do_spectral: bool,
    do_activation: bool,
    activation_nb_clusters: int,
    activation_nb_dims: int,
    activation_reduce: str,
    activation_cluster_analysis: str,
    activation_ex_re_threshold: str,
    do_neural_cleanse: bool,
    nc_input_layer: int,
    nc_output_layer: int,
    spectral_eps_multiplier: float,
    spectral_reject_rate_target: float,
    activation_reject_rate_target: float,
    torch_gm_learning_rate: float = 0.1,
    torch_gm_decay_coeff: float = 0.1,
    torch_gm_decay_iter: int = 20,
    torch_sa_learning_rate: float = 0.1,
    torch_sa_decay_coeff: float = 0.1,
    torch_sa_decay_iter: int = 100,
):
    if STATE.workflow_running and not STATE.interrupt_confirmed:
        yield _build_workflow_already_running_outputs()
        return
    _prepare_workflow_run("torch")
    if STATE.splits is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start PyTorch pipeline",
            progress_state="error",
            progress_detail="Please load an NPZ dataset first.",
            run_log="Please load an NPZ dataset first.",
        )
        return
    if STATE.torch_classifier is None or STATE.torch_info is None:
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start PyTorch pipeline",
            progress_state="error",
            progress_detail="Please validate the model in the 'Model (PyTorch .pt)' tab first.",
            run_log="Please validate the model in the 'Model (PyTorch .pt)' tab first.",
        )
        return
    if not _torch_supports_activation_hooks(STATE.torch_info):
        if torch_attack_name == "Feature Collision (ART, PyTorch)":
            message = "TorchScript ScriptModule does not support forward hooks, so Feature Collision cannot run. Use a non-TorchScript serialized nn.Module or choose an attack that does not depend on activations."
            yield _build_workflow_outputs(
                progress=0.0,
                progress_stage="Unable to start PyTorch pipeline",
                progress_state="error",
                progress_detail=message,
                run_log=message,
            )
            return
        if bool(do_spectral) or bool(do_activation):
            message = "TorchScript ScriptModule does not support forward hooks, so Spectral Signature and Activation Defence cannot run. Disable those defenses or use a non-TorchScript serialized nn.Module."
            yield _build_workflow_outputs(
                progress=0.0,
                progress_stage="Unable to start PyTorch pipeline",
                progress_state="error",
                progress_detail=message,
                run_log=message,
            )
            return
    if torch_attack_name == "Feature Collision (ART, PyTorch)" and not str(torch_feature_layer).strip():
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start PyTorch pipeline",
            progress_state="error",
            progress_detail="Feature Collision requires a PyTorch feature_layer selection.",
            run_log="Feature Collision requires a PyTorch feature_layer selection.",
        )
        return
    if torch_attack_name in ("Backdoor Poisoning (ART, PyTorch)", TORCH_SLEEPER_ATTACK_NAME) and (trigger_image is None or trigger_mask is None):
        attack_label = "Backdoor Poisoning" if torch_attack_name == "Backdoor Poisoning (ART, PyTorch)" else "Sleeper Agent"
        message = f"{attack_label} requires both trigger_image and trigger_mask uploads."
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start PyTorch pipeline",
            progress_state="error",
            progress_detail=message,
            run_log=message,
        )
        return

    activation_nb_clusters = _normalize_activation_nb_clusters(
        activation_cluster_analysis,
        activation_nb_clusters,
    )

    run_seed = _generate_run_seed()
    seed_everything(run_seed)
    np.random.seed(run_seed)

    splits = STATE.splits
    preprocess_t = _choose_tf_inputs(preprocess_choice, splits)
    normalize = preprocess_choice != "raw[0,1]"

    x_train_raw_fit, y_train_fit = _subsample_train(splits.x_train, splits.y_train.astype(np.int64), train_mode, max_train_samples, run_seed)
    x_train_nhwc = preprocess_t.to_numpy_nhwc(x_train_raw_fit, normalize=normalize)
    y_test = splits.y_test.astype(np.int64)
    x_test_nchw_clean = _nhwc_to_nchw(preprocess_t.to_numpy_nhwc(splits.x_test, normalize=normalize))

    x_train_fit_nhwc = x_train_nhwc
    x_train_fit_nchw = _nhwc_to_nchw(x_train_fit_nhwc)

    if isinstance(target_label, str):
        try:
            target_label_primary = int(target_label.split(",")[0].strip())
        except Exception:
            target_label_primary = int(float(target_label))
    else:
        target_label_primary = int(target_label)

    eval_metric_name = "ASR"
    eval_metric_detail = "test set"
    eval_x_nchw: Optional[np.ndarray] = None
    eval_conditional_metric_name: Optional[str] = None
    eval_conditional_metric_detail: Optional[str] = None
    targeted_eval_raw_x: Optional[np.ndarray] = None
    targeted_eval_raw_y: Optional[np.ndarray] = None
    targeted_eval_selected_label: Optional[int] = None
    fc_target_raw: Optional[np.ndarray] = None
    fc_target_index: Optional[int] = None
    fc_target_split: Optional[str] = None
    fc_target_split_total: Optional[int] = None
    fc_target_true_label: Optional[int] = None
    fc_target_selection_rule: Optional[str] = None
    fc_base_pred_label: Optional[int] = None
    fc_attacked_pred_label: Optional[int] = None
    fc_defended_pred_label: Optional[int] = None
    gm_target_raw: Optional[np.ndarray] = None
    gm_target_nhwc: Optional[np.ndarray] = None
    gm_selected_label: Optional[int] = None
    gm_selected_idx: Optional[int] = None
    gm_selected_total: Optional[int] = None
    gm_eval_mode: Optional[str] = None
    gm_base_pred_label: Optional[int] = None
    gm_attacked_pred_label: Optional[int] = None
    gm_defended_pred_label: Optional[int] = None
    requested_poison_fraction = float(poison_fraction)
    gm_learning_rate_schedule = _build_hidden_style_attack_lr_schedule(
        torch_gm_learning_rate,
        torch_gm_decay_coeff,
        torch_gm_decay_iter,
        torch_gm_max_epochs,
    )
    sa_learning_rate_schedule = _build_hidden_style_attack_lr_schedule(
        torch_sa_learning_rate,
        torch_sa_decay_coeff,
        torch_sa_decay_iter,
        torch_sa_max_epochs,
    )
    param_summary_text = _build_torch_selected_param_summary(
        train_mode=train_mode,
        max_train_samples=max_train_samples if train_mode == "Quick" else "all",
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=run_seed,
        attack_train_init=attack_train_init,
        defense_train_init=defense_train_init,
        preprocess_choice=preprocess_choice,
        torch_attack_name=torch_attack_name,
        torch_feature_layer=torch_feature_layer,
        gm_target_split=gm_target_split,
        gm_target_index=int(gm_target_index),
        target_label_primary=int(target_label_primary),
        source_label=int(source_label),
        poison_fraction=float(poison_fraction),
        trigger_location=trigger_location,
        trigger_alpha=float(trigger_alpha),
        trigger_scale=float(trigger_scale),
        fc_learning_rate=float(fc_learning_rate),
        fc_decay_coeff=float(fc_decay_coeff),
        fc_stopping_tol=float(fc_stopping_tol),
        fc_obj_threshold=str(fc_obj_threshold),
        fc_num_old_obj=int(fc_num_old_obj),
        fc_max_iter=int(fc_max_iter),
        fc_similarity_coeff=float(fc_similarity_coeff),
        fc_watermark=str(fc_watermark),
        torch_gm_percent_poison=float(torch_gm_percent_poison),
        torch_gm_epsilon=float(torch_gm_epsilon),
        torch_gm_max_trials=int(torch_gm_max_trials),
        torch_gm_max_epochs=int(torch_gm_max_epochs),
        torch_gm_batch_size=int(torch_gm_batch_size),
        torch_gm_learning_rate=float(torch_gm_learning_rate),
        torch_gm_decay_coeff=float(torch_gm_decay_coeff),
        torch_gm_decay_iter=int(torch_gm_decay_iter),
        torch_gm_learning_rate_schedule=gm_learning_rate_schedule,
        torch_sa_percent_poison=float(torch_sa_percent_poison),
        torch_sa_epsilon=float(torch_sa_epsilon),
        torch_sa_max_trials=int(torch_sa_max_trials),
        torch_sa_max_epochs=int(torch_sa_max_epochs),
        torch_sa_batch_size=int(torch_sa_batch_size),
        torch_sa_learning_rate=float(torch_sa_learning_rate),
        torch_sa_decay_coeff=float(torch_sa_decay_coeff),
        torch_sa_decay_iter=int(torch_sa_decay_iter),
        torch_sa_learning_rate_schedule=sa_learning_rate_schedule,
        do_spectral=bool(do_spectral),
        do_activation=bool(do_activation),
        activation_nb_clusters=int(activation_nb_clusters),
        activation_nb_dims=int(activation_nb_dims),
        activation_reduce=str(activation_reduce),
        activation_cluster_analysis=str(activation_cluster_analysis),
        activation_ex_re_threshold=str(activation_ex_re_threshold),
        do_neural_cleanse=bool(do_neural_cleanse),
        spectral_eps_multiplier=float(spectral_eps_multiplier),
        spectral_reject_rate_target=float(spectral_reject_rate_target),
        activation_reject_rate_target=float(activation_reject_rate_target),
        has_effective_torch_defense=bool(do_spectral) or bool(do_activation),
    )
    dataset_file_name = _display_uploaded_name(STATE.npz_path, getattr(STATE, "npz_display_name", None))
    model_file_name = _display_uploaded_name(STATE.torch_model_path, getattr(STATE, "torch_model_display_name", None))
    log_lines: List[str] = ["== PyTorch Pipeline ==", f"attack={torch_attack_name}"]

    def log(message: str) -> None:
        text = str(message)
        log_lines.append(text)
        _emit_live_workflow_log(text)

    log(f"dataset_file={dataset_file_name}")
    log(f"model_file={model_file_name}")
    log(f"run_seed={run_seed}")

    try:
        baseline_clf, _baseline_info = _load_fresh_torch_classifier_from_state()
    except Exception as exc:
        message = f"Failed to rebuild the validated PyTorch classifier: {type(exc).__name__}: {exc}"
        log(message)
        yield _build_workflow_outputs(
            progress=0.0,
            progress_stage="Unable to start PyTorch pipeline",
            progress_state="error",
            progress_detail=message,
            run_log=message,
        )
        return

    log("baseline_classifier=reloaded from validated model package")

    def emit(
        progress_value: float,
        stage: str,
        *,
        detail: str = "",
        state: str = "running",
        metrics_text: str = "",
        plot_a_path=None,
        plot_b_path=None,
        plot_c_path=None,
        plot_d_path=None,
        zip_file=None,
        gallery=None,
        interrupt_button_update=None,
        interrupt_message_update=None,
        interrupt_confirm_button_update=None,
        interrupt_cancel_button_update=None,
    ):
        return _build_workflow_outputs(
            progress=progress_value,
            progress_stage=stage,
            progress_state=state,
            progress_detail=detail,
            param_summary=param_summary_text,
            run_log=_compose_workflow_log(log_lines, stage, detail),
            metrics_md=metrics_text,
            plot_a=plot_a_path,
            plot_b=plot_b_path,
            plot_c=plot_c_path,
            plot_d=plot_d_path,
            download_zip=zip_file,
            poisoned_gallery=gallery,
            interrupt_button_update=interrupt_button_update,
            interrupt_message_update=interrupt_message_update,
            interrupt_confirm_button_update=interrupt_confirm_button_update,
            interrupt_cancel_button_update=interrupt_cancel_button_update,
        )

    interrupt_message_update, interrupt_confirm_button_update, interrupt_cancel_button_update = _interrupt_confirmation_hidden_updates()
    yield emit(
        0.03,
        "Prepare PyTorch pipeline",
        detail="Load data, preprocessing, and attack settings",
        interrupt_button_update=_interrupt_button_running_update(),
        interrupt_message_update=interrupt_message_update,
        interrupt_confirm_button_update=interrupt_confirm_button_update,
        interrupt_cancel_button_update=interrupt_cancel_button_update,
    )
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    if torch_attack_name == TORCH_GM_ATTACK_NAME:
        try:
            gm_target_nhwc, gm_selected_label, gm_selected_idx, gm_selected_total = _pick_target_sample_nhwc(
                splits=splits,
                split_name=gm_target_split,
                sample_index=int(gm_target_index),
                preprocess=preprocess_t,
                normalize=normalize,
            )
        except Exception as exc:
            message = f"Gradient Matching target sample selection failed: {type(exc).__name__}: {exc}"
            log(message)
            yield emit(0.03, "Target sample selection failed", detail=message, state="error")
            return

        x_split_raw, y_split_raw = _split_xy(splits, gm_target_split)
        gm_target_raw = np.asarray(x_split_raw[int(gm_selected_idx) : int(gm_selected_idx) + 1])

        if str(gm_target_split).strip().lower() == "train":
            gm_eval_mode = "selected_target_sample"
            eval_metric_name = "Selected target-sample success"
            eval_metric_detail = (
                f"split={gm_target_split}, target_idx={int(gm_selected_idx)}, "
                f"target_sample_label={int(gm_selected_label)}, desired_pred={int(target_label_primary)}"
            )
        else:
            gm_eval_mode = "held_out_target_set"
            targeted_eval_raw_x = x_split_raw
            targeted_eval_raw_y = np.asarray(y_split_raw).astype(np.int64).reshape(-1)
            targeted_eval_selected_label = int(gm_selected_label)
            target_set_count = int(np.sum(targeted_eval_raw_y == int(gm_selected_label)))
            if target_set_count <= 0:
                target_set_count = int(gm_target_raw.shape[0]) if gm_target_raw is not None else 1
            eval_metric_name = "Held-out target-set success"
            eval_metric_detail = (
                f"split={gm_target_split}, target_sample_label={int(gm_selected_label)}, "
                f"desired_pred={int(target_label_primary)}, n={int(target_set_count)}"
            )
    elif torch_attack_name == "Feature Collision (ART, PyTorch)":
        if int(source_label) == int(target_label_primary):
            message = "Feature Collision requires different source_label and target_label values. Otherwise the baseline would be trivially successful."
            log(message)
            yield emit(0.03, "Invalid Feature Collision settings", detail=message, state="error")
            return
        try:
            fc_target_raw, fc_target_true_label, fc_target_index, fc_target_split, fc_target_split_total, fc_base_pred_label, fc_target_selection_rule = _pick_fc_target_sample_raw(
                classifier=baseline_clf,
                splits=splits,
                split_names=["val", "test"],
                target_label=int(target_label_primary),
                source_label=int(source_label),
                preprocess=preprocess_t,
                normalize=normalize,
                batch_size=int(batch_size),
                seed=run_seed,
            )
        except Exception as exc:
            message = f"Feature Collision held-out target selection failed: {type(exc).__name__}: {exc}"
            log(message)
            yield emit(0.03, "Feature Collision target selection failed", detail=message, state="error")
            return

        eval_metric_name = "Target-instance attack success"
        eval_metric_detail = (
            f"held-out split={fc_target_split}, target_idx={fc_target_index}, "
            f"true_label={fc_target_true_label}, desired_pred=source_label={int(source_label)}, "
            f"baseline_pred={fc_base_pred_label}, selection_rule={fc_target_selection_rule}"
        )
    elif torch_attack_name == "Backdoor Poisoning (ART, PyTorch)":
        eval_x_nchw = _apply_trigger_to_dataset_nchw(
            x_test_nchw_clean,
            trigger_image,
            trigger_mask,
            trigger_location,
            float(trigger_alpha),
            float(trigger_scale),
        )
        eval_metric_name = "Triggered target rate"
        eval_metric_detail = "all triggered test samples"
        eval_conditional_metric_name = "Conditional ASR"
        eval_conditional_metric_detail = f"triggered test set, src={int(source_label)}->tgt={int(target_label_primary)}"
    elif torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
        if int(source_label) == int(target_label_primary):
            message = "Sleeper Agent requires different source_label and target_label values."
            log(message)
            yield emit(0.03, "Invalid Sleeper Agent settings", detail=message, state="error")
            return
        eval_x_nchw = _apply_trigger_to_dataset_nchw(
            x_test_nchw_clean,
            trigger_image,
            trigger_mask,
            trigger_location,
            float(trigger_alpha),
            float(trigger_scale),
        )
        eval_metric_name = "Source-conditioned triggered success"
        eval_metric_detail = f"triggered test set, src={int(source_label)}->tgt={int(target_label_primary)}"
        requested_poison_fraction = float(torch_sa_percent_poison)

    base_acc_test = _eval_art_classifier_from_raw_batches(
        baseline_clf,
        x_raw=splits.x_test,
        y_raw=y_test,
        preprocess=preprocess_t,
        normalize=normalize,
        batch_size=int(batch_size),
    )
    if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_target_raw is not None:
        base_asr = float(int(fc_base_pred_label == int(source_label))) if fc_base_pred_label is not None else float("nan")
    elif torch_attack_name == TORCH_GM_ATTACK_NAME and gm_eval_mode == "selected_target_sample" and gm_target_raw is not None:
        base_asr, gm_base_pred_label = _eval_target_instance_success_from_raw(
            baseline_clf,
            x_raw_one=gm_target_raw,
            desired_label=int(target_label_primary),
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
    elif targeted_eval_raw_x is not None and targeted_eval_raw_y is not None and targeted_eval_selected_label is not None:
        base_asr, gm_eval_count = _eval_asr_from_raw_batches(
            baseline_clf,
            x_raw=targeted_eval_raw_x,
            y_raw=targeted_eval_raw_y,
            target_label=target_label_primary,
            selected_label=int(targeted_eval_selected_label),
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
        if torch_attack_name == TORCH_GM_ATTACK_NAME and gm_selected_label is not None:
            eval_metric_detail = (
                f"split={gm_target_split}, target_sample_label={int(gm_selected_label)}, "
                f"desired_pred={int(target_label_primary)}, n={int(gm_eval_count)}"
            )
        elif torch_attack_name == "Feature Collision (ART, PyTorch)":
            eval_metric_detail = (
                f"clean test set, source_label={int(source_label)}->"
                f"target_label={int(target_label_primary)}, n={int(gm_eval_count)}"
            )
    elif eval_x_nchw is not None:
        if torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
            base_asr = _eval_asr_conditional_from_nchw_batches(
                baseline_clf,
                x_nchw=eval_x_nchw,
                y_true_int=y_test,
                source_label=int(source_label),
                target_label=int(target_label_primary),
                batch_size=int(batch_size),
            )
        else:
            base_asr = _eval_asr_from_nchw_batches(
                baseline_clf,
                x_nchw=eval_x_nchw,
                target_label=target_label_primary,
                batch_size=int(batch_size),
            )
    else:
        base_asr = float("nan")

    log(f"baseline acc={base_acc_test:.4f}")
    log(f"baseline {eval_metric_name}={base_asr:.4f}")
    yield emit(0.12, "PyTorch baseline complete", detail="Start running the attack")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    if torch_attack_name == "Backdoor Poisoning (ART, PyTorch)" and eval_x_nchw is not None:
        base_casr = _eval_asr_conditional_from_nchw_batches(
            baseline_clf,
            x_nchw=eval_x_nchw,
            y_true_int=y_test,
            source_label=int(source_label),
            target_label=int(target_label_primary),
            batch_size=int(batch_size),
        )
    else:
        base_casr = None

    poisoned_indices: List[int] = []
    attack_meta: Dict[str, Any] = {}

    if torch_attack_name == "Feature Collision (ART, PyTorch)":
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        fc_params = FeatureCollisionParams(
            pp_poison=float(poison_fraction),
            feature_layer=torch_feature_layer,
            learning_rate=float(fc_learning_rate),
            decay_coeff=float(fc_decay_coeff),
            stopping_tol=float(fc_stopping_tol),
            obj_threshold=_parse_optional_float(fc_obj_threshold),
            num_old_obj=int(fc_num_old_obj),
            max_iter=max(1, int(fc_max_iter)),
            similarity_coeff=float(fc_similarity_coeff),
            watermark=_parse_optional_float(fc_watermark),
            verbose=True,
        )
        with _capture_external_logs(log):
            x_train_poisoned_nchw, y_train_poisoned, poisoned_indices, attack_meta = run_feature_collision_art(
                classifier=baseline_clf,
                x_train_nchw=x_train_fit_nchw,
                y_train_int=y_train_fit,
                source_label=int(source_label),
                target_label=int(target_label_primary),
                x_target_nchw=None if fc_target_raw is None else _nhwc_to_nchw(
                    preprocess_t.to_numpy_nhwc(fc_target_raw, normalize=normalize).astype(np.float32, copy=False)
                ),
                target_split=fc_target_split,
                target_index=fc_target_index,
                target_true_label=fc_target_true_label,
                params=fc_params,
                seed=run_seed,
            )
        attack_meta["instance_eval"] = {
            "metric": "target_instance_attack_success",
            "detail": eval_metric_detail,
            "target_index": fc_target_index,
            "target_split": fc_target_split,
            "target_split_total": fc_target_split_total,
            "target_true_label": fc_target_true_label,
            "selection_rule": fc_target_selection_rule,
            "desired_pred_label": int(source_label),
            "baseline_pred_label": fc_base_pred_label,
        }
    elif torch_attack_name == "Backdoor Poisoning (ART, PyTorch)":
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        bp_params = BackdoorPoisoningParams(
            pp_poison=float(poison_fraction),
            source_label=int(source_label),
            location=trigger_location,
            alpha=float(trigger_alpha),
            scale=float(trigger_scale),
        )
        with _capture_external_logs(log):
            x_train_poisoned_nchw, y_train_poisoned, poisoned_indices, attack_meta = run_backdoor_poisoning_pytorch(
                x_train_nchw=x_train_fit_nchw,
                y_train_int=y_train_fit,
                target_label=int(target_label_primary),
                trigger_image=trigger_image,
                trigger_mask=trigger_mask,
                params=bp_params,
                seed=run_seed,
            )
    elif torch_attack_name == TORCH_GM_ATTACK_NAME:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        gm_params = GradientMatchingParams(
            percent_poison=float(torch_gm_percent_poison),
            epsilon=float(torch_gm_epsilon),
            max_trials=int(torch_gm_max_trials),
            max_epochs=int(torch_gm_max_epochs),
            learning_rate_schedule=gm_learning_rate_schedule,
            batch_size=int(torch_gm_batch_size),
        )
        if gm_target_nhwc is None or gm_selected_label is None or gm_selected_idx is None or gm_selected_total is None:
            message = "Gradient Matching target sample state was lost. Please choose the target sample again."
            log(message)
            yield emit(0.18, "Gradient Matching state lost", detail=message, state="error")
            return

        x_trigger = _nhwc_to_nchw(gm_target_nhwc)
        y_trigger = np.array([int(target_label_primary)], dtype=np.int64)

        if baseline_clf.clip_values is None:
            clip_values = (0.0, 1.0)
        elif isinstance(baseline_clf.clip_values, (tuple, list)) and len(baseline_clf.clip_values) == 2:
            clip_values = tuple(float(v) for v in baseline_clf.clip_values)
        else:
            clip_values = (0.0, 1.0)

        attack = GradientMatchingAttack(
            classifier=baseline_clf,
            percent_poison=float(gm_params.percent_poison),
            epsilon=float(gm_params.epsilon),
            max_trials=int(gm_params.max_trials),
            max_epochs=int(gm_params.max_epochs),
            learning_rate_schedule=gm_params.learning_rate_schedule,
            batch_size=int(gm_params.batch_size),
            clip_values=clip_values,
            verbose=2,
        )
        with _capture_external_logs(log):
            x_train_poisoned_nchw, y_train_poisoned, gm_poison_mode = _run_gm_poison_with_pickle_fallback(
                attack,
                x_trigger=x_trigger,
                y_trigger=y_trigger,
                x_train=x_train_fit_nchw,
                y_train=y_train_fit,
            )
        diff = np.max(np.abs(x_train_poisoned_nchw - x_train_fit_nchw), axis=(1, 2, 3))
        poisoned_indices = np.where(diff > 1e-6)[0].tolist()
        attack_meta = {
            "name": "GradientMatchingAttack",
            "backend": "pytorch",
            "attack_type": "clean_label_poisoning",
            "target_label": int(target_label_primary),
            "target_sample": {
                "split": str(gm_target_split),
                "index": int(gm_selected_idx),
                "total_in_split": int(gm_selected_total),
                "source_label": int(gm_selected_label),
                "target_sample_label": int(gm_selected_label),
            },
            "targeted_eval": {
                "metric": "selected_target_sample_success" if gm_eval_mode == "selected_target_sample" else "held_out_target_set_success",
                "detail": eval_metric_detail,
            },
            "poisoned_count": int(len(poisoned_indices)),
            "poisoned_fraction": float(len(poisoned_indices) / max(1, x_train_fit_nchw.shape[0])),
            "percent_poison_requested": float(gm_params.percent_poison),
            "epsilon": float(gm_params.epsilon),
            "max_trials": int(gm_params.max_trials),
            "max_epochs": int(gm_params.max_epochs),
            "batch_size": int(gm_params.batch_size),
            "learning_rate_schedule": {
                "rates": list(gm_learning_rate_schedule[0]),
                "epochs": list(gm_learning_rate_schedule[1]),
            },
            "dataloader_mode": gm_poison_mode,
        }
        requested_poison_fraction = float(gm_params.percent_poison)
    elif torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        sa_params = SleeperAgentParams(
            percent_poison=float(torch_sa_percent_poison),
            epsilon=float(torch_sa_epsilon),
            max_trials=int(torch_sa_max_trials),
            max_epochs=int(torch_sa_max_epochs),
            learning_rate_schedule=sa_learning_rate_schedule,
            batch_size=int(torch_sa_batch_size),
            retrain_batch_size=int(torch_sa_batch_size),
            scale=float(trigger_scale),
        )
        try:
            with _capture_external_logs(log):
                x_train_poisoned_nchw, y_train_poisoned, poisoned_indices, attack_meta = run_sleeper_agent_pytorch(
                    classifier=baseline_clf,
                    x_train_nchw=x_train_fit_nchw,
                    y_train_int=y_train_fit,
                    x_test_nchw=x_test_nchw_clean,
                    y_test_int=y_test,
                    target_label=int(target_label_primary),
                    source_label=int(source_label),
                    trigger_image=trigger_image,
                    trigger_mask=trigger_mask,
                    params=sa_params,
                    seed=run_seed,
                )
        except Exception as exc:
            raise RuntimeError(f"Sleeper Agent attack failed: {type(exc).__name__}: {exc}") from exc
        attack_meta["targeted_eval"] = {
            "metric": "source_conditioned_triggered_success",
            "detail": eval_metric_detail,
        }
    else:
        log("Unknown PyTorch attack")
        yield emit(0.18, "Unsupported PyTorch attack", detail="Unknown PyTorch attack", state="error")
        return

    log(f"poisoned_count={len(poisoned_indices)}")
    yield emit(0.28, "Attack complete", detail=f"poisoned_count={len(poisoned_indices)}; starting attacked retraining")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    try:
        attacked_clf, attack_init_detail = _build_torch_attack_stage_classifier(baseline_clf, attack_train_init, run_seed)
    except Exception as exc:
        message = f"Attack-stage classifier initialization failed: {type(exc).__name__}: {exc}"
        log(message)
        yield emit(0.28, "Attack initialization failed", detail=message, state="error")
        return

    log(f"attack retrain init={attack_train_init} ({attack_init_detail})")

    y_train_poisoned_oh = _to_onehot(y_train_poisoned, int(STATE.torch_info.num_classes))
    attack_retrain_history: List[Dict[str, Any]] = []
    defense_retrain_history: List[Dict[str, Any]] = []
    total_attack_epochs = max(1, int(epochs))
    for epoch_idx in range(total_attack_epochs):
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        attacked_clf.fit(
            x_train_poisoned_nchw,
            y_train_poisoned_oh,
            batch_size=int(batch_size),
            nb_epochs=1,
            verbose=False,
        )
        attack_loss = _append_retrain_loss(
            attack_retrain_history,
            epoch_idx + 1,
            _compute_classifier_mean_loss(attacked_clf, x_train_poisoned_nchw, y_train_poisoned_oh, int(batch_size)),
        )
        if np.isfinite(attack_loss):
            log(f"attacked retrain epoch {epoch_idx + 1}/{total_attack_epochs} done | loss={attack_loss:.6f}")
        else:
            log(f"attacked retrain epoch {epoch_idx + 1}/{total_attack_epochs} done | loss=unavailable")
        yield emit(
            _progress_fraction(0.3, 0.56, epoch_idx + 1, total_attack_epochs),
            "Attack retraining",
            detail=f"epoch {epoch_idx + 1}/{total_attack_epochs}",
        )
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return

    attacked_acc_test = _eval_art_classifier_from_raw_batches(
        attacked_clf,
        x_raw=splits.x_test,
        y_raw=y_test,
        preprocess=preprocess_t,
        normalize=normalize,
        batch_size=int(batch_size),
    )
    if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_target_raw is not None:
        attacked_asr, fc_attacked_pred_label = _eval_target_instance_success_from_raw(
            attacked_clf,
            x_raw_one=fc_target_raw,
            desired_label=int(source_label),
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
    elif torch_attack_name == TORCH_GM_ATTACK_NAME and gm_eval_mode == "selected_target_sample" and gm_target_raw is not None:
        attacked_asr, gm_attacked_pred_label = _eval_target_instance_success_from_raw(
            attacked_clf,
            x_raw_one=gm_target_raw,
            desired_label=int(target_label_primary),
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
    elif targeted_eval_raw_x is not None and targeted_eval_raw_y is not None and targeted_eval_selected_label is not None:
        attacked_asr, _ = _eval_asr_from_raw_batches(
            attacked_clf,
            x_raw=targeted_eval_raw_x,
            y_raw=targeted_eval_raw_y,
            target_label=target_label_primary,
            selected_label=int(targeted_eval_selected_label),
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
    elif eval_x_nchw is not None:
        if torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
            attacked_asr = _eval_asr_conditional_from_nchw_batches(
                attacked_clf,
                x_nchw=eval_x_nchw,
                y_true_int=y_test,
                source_label=int(source_label),
                target_label=int(target_label_primary),
                batch_size=int(batch_size),
            )
        else:
            attacked_asr = _eval_asr_from_nchw_batches(
                attacked_clf,
                x_nchw=eval_x_nchw,
                target_label=target_label_primary,
                batch_size=int(batch_size),
            )
    else:
        attacked_asr = float("nan")

    if torch_attack_name == "Backdoor Poisoning (ART, PyTorch)" and eval_x_nchw is not None:
        attacked_casr = _eval_asr_conditional_from_nchw_batches(
            attacked_clf,
            x_nchw=eval_x_nchw,
            y_true_int=y_test,
            source_label=int(source_label),
            target_label=int(target_label_primary),
            batch_size=int(batch_size),
        )
    else:
        attacked_casr = None
    log(f"attacked acc={attacked_acc_test:.4f}")
    log(f"attacked {eval_metric_name}={attacked_asr:.4f}")
    yield emit(0.62, "Run defenses", detail="Spectral / Activation / reporting")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    defense_results = []
    roc_list = []
    n_train_total = int(x_train_poisoned_nchw.shape[0])
    spectral_scores_all: Optional[np.ndarray] = None
    activation_scores_all: Optional[np.ndarray] = None
    activation_defense_output: Optional[Dict[str, Any]] = None
    spectral_defense_output: Optional[Dict[str, Any]] = None
    spectral_candidates = np.array([], dtype=np.int64)
    activation_candidates = np.array([], dtype=np.int64)
    spectral_selected_after_cap = np.array([], dtype=np.int64)
    activation_selected_after_cap = np.array([], dtype=np.int64)
    spectral_max_drop = 0
    activation_max_drop = 0

    is_clean_gt = np.ones((x_train_fit_nchw.shape[0],), dtype=np.int64)
    if poisoned_indices:
        is_clean_gt[np.array(poisoned_indices, dtype=np.int64)] = 0
    is_poison_gt = 1 - is_clean_gt

    if do_spectral:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        spectral_high_risk_labels = _infer_spectral_high_risk_labels(
            attack_name=torch_attack_name,
            attack_meta=attack_meta,
            fallback_target_labels=[int(target_label_primary)],
        )
        spectral_expected_pp_poison = _estimate_expected_poison_rate(
            poisoned_indices=poisoned_indices,
            n_total=n_train_total,
            fallback_rate=float(poison_fraction),
        )
        sp = SpectralParams(
            expected_pp_poison=spectral_expected_pp_poison,
            batch_size=int(batch_size),
            eps_multiplier=float(spectral_eps_multiplier),
        )
        out = run_spectral_signature_defense(
            classifier=attacked_clf,
            x_train=x_train_poisoned_nchw,
            y_train_int=y_train_poisoned,
            is_clean_gt=is_clean_gt,
            params=sp,
        )
        spectral_defense_output = out
        scores = np.array(out["scores"], dtype=np.float32)
        spectral_scores_all = scores
        roc = roc_auc_from_scores(is_poison_gt=is_poison_gt, scores=scores)
        roc["name"] = "SpectralSignatureDefense"
        roc_list.append(roc)

        raw_drop_idx = np.array(out.get("flagged_indices", []), dtype=np.int64)
        scoped_drop_idx = _restrict_indices_to_labels(
            raw_drop_idx,
            y_train_poisoned,
            spectral_high_risk_labels,
        )
        spectral_candidates = scoped_drop_idx
        spectral_max_drop = _cap_drop_count(n_train_total, float(spectral_reject_rate_target))
        used_drop_idx, spectral_pick_mode = _select_ranked_or_seeded_random(
            indices=scoped_drop_idx,
            max_count=spectral_max_drop,
            scores=scores,
            seed=run_seed,
        )
        spectral_selected_after_cap = used_drop_idx
        defense_results.append(
            {
                "name": out["name"],
                "flagged_count": len(out["flagged_indices"]),
                "flagged_count_in_scope": int(scoped_drop_idx.size),
                "dropped_count_after_cap": int(used_drop_idx.size),
                "auc": roc.get("auc"),
                "confusion_matrix_json": out["confusion_matrix_json"],
                "expected_pp_poison": float(spectral_expected_pp_poison),
                "eps_multiplier": float(spectral_eps_multiplier),
                "high_risk_labels": spectral_high_risk_labels,
                "reject_rate_target": float(spectral_reject_rate_target),
                "max_drop_cap": int(spectral_max_drop),
                "pick_mode": spectral_pick_mode,
            }
        )
        log(f"Spectral expected_pp_poison={spectral_expected_pp_poison:.6f}")
        log(f"Spectral eps_multiplier={float(spectral_eps_multiplier):.4f}")
        if spectral_high_risk_labels:
            log(f"Spectral high-risk labels={spectral_high_risk_labels}")
        log(
            f"Spectral drop: flagged={len(out['flagged_indices'])}, "
            f"in_scope={int(scoped_drop_idx.size)}, after_cap={int(used_drop_idx.size)}, max_drop={int(spectral_max_drop)}"
        )

    if do_activation:
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        ap = ActivationParams(
            nb_clusters=int(activation_nb_clusters),
            clustering_method="KMeans",
            nb_dims=int(activation_nb_dims),
            reduce=str(activation_reduce),
            cluster_analysis=str(activation_cluster_analysis),
            ex_re_threshold=_parse_optional_float(activation_ex_re_threshold),
        )
        out = run_activation_defence(
            classifier=attacked_clf,
            x_train=x_train_poisoned_nchw,
            y_train_int=y_train_poisoned,
            is_clean_gt=is_clean_gt,
            params=ap,
        )
        activation_defense_output = out
        defense_results.append(
            {
                "name": out["name"],
                "flagged_count": len(out["flagged_indices"]),
                "dropped_count_after_cap": 0,
                "auc": None,
                "confusion_matrix_json": out["confusion_matrix_json"],
            }
        )

        flagged = np.where(np.array(out["is_clean_lst"], dtype=np.int64) == 0)[0]
        activation_candidates = np.asarray(flagged, dtype=np.int64)
        activation_scores_all = _compute_activation_scores(
            y_train_int=y_train_poisoned,
            clusters_by_class=out.get("clusters_by_class", []),
            red_activations_by_class=out.get("red_activations_by_class", []),
            assigned_clean_by_class=out.get("assigned_clean_by_class", []),
        )
        activation_max_drop = _cap_drop_count(n_train_total, float(activation_reject_rate_target))
        drop_idx, activation_pick_mode = _select_ranked_or_seeded_random(
            indices=flagged,
            max_count=activation_max_drop,
            scores=activation_scores_all,
            seed=run_seed,
        )
        activation_selected_after_cap = drop_idx
        defense_results[-1]["dropped_count_after_cap"] = int(drop_idx.size)
        defense_results[-1]["reject_rate_target"] = float(activation_reject_rate_target)
        defense_results[-1]["max_drop_cap"] = int(activation_max_drop)
        defense_results[-1]["pick_mode"] = activation_pick_mode

    filtered_idx_keep = _keep_indices_after_selected_union(
        n_train_total,
        spectral_selected_after_cap,
        activation_selected_after_cap,
    )
    dropped_preview = int(n_train_total - filtered_idx_keep.size)
    log(f"defense union filtered_count={dropped_preview}")

    x_train_def = x_train_poisoned_nchw[filtered_idx_keep]
    y_train_def = y_train_poisoned[filtered_idx_keep]
    y_train_def_oh = _to_onehot(y_train_def, int(STATE.torch_info.num_classes))

    has_effective_torch_defense = bool(do_spectral) or bool(do_activation)
    defended_clf = None

    if bool(do_neural_cleanse):
        defense_results.append(
            {
                "name": "NeuralCleanse",
                "flagged_count": 0,
                "dropped_count_after_cap": 0,
                "auc": None,
                "confusion_matrix_json": None,
                "note": "Neural Cleanse is currently unsupported in the PyTorch path (Keras only)",
            }
        )

    if has_effective_torch_defense:
        yield emit(0.74, "Defense retraining", detail="Start defended retraining")
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return
        try:
            defended_clf, defense_init_detail = _build_torch_defense_stage_classifier(attacked_clf, defense_train_init, run_seed)
        except Exception as exc:
            message = f"Defense-stage classifier initialization failed: {type(exc).__name__}: {exc}"
            log(message)
            yield emit(0.74, "Defense initialization failed", detail=message, state="error")
            return
        log(f"defense retrain init={defense_train_init} ({defense_init_detail})")
        total_defense_epochs = max(1, int(epochs))
        for epoch_idx in range(total_defense_epochs):
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return
            defended_clf.fit(
                x_train_def,
                y_train_def_oh,
                batch_size=int(batch_size),
                nb_epochs=1,
                verbose=False,
            )
            defense_loss = _append_retrain_loss(
                defense_retrain_history,
                epoch_idx + 1,
                _compute_classifier_mean_loss(defended_clf, x_train_def, y_train_def_oh, int(batch_size)),
            )
            if np.isfinite(defense_loss):
                log(f"defended retrain epoch {epoch_idx + 1}/{total_defense_epochs} done | loss={defense_loss:.6f}")
            else:
                log(f"defended retrain epoch {epoch_idx + 1}/{total_defense_epochs} done | loss=unavailable")
            yield emit(
                _progress_fraction(0.76, 0.9, epoch_idx + 1, total_defense_epochs),
                "Defense retraining",
                detail=f"epoch {epoch_idx + 1}/{total_defense_epochs}",
            )
            if _should_interrupt_workflow():
                yield _build_idle_workflow_outputs()
                return

        defended_acc_test = _eval_art_classifier_from_raw_batches(
            defended_clf,
            x_raw=splits.x_test,
            y_raw=y_test,
            preprocess=preprocess_t,
            normalize=normalize,
            batch_size=int(batch_size),
        )
        if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_target_raw is not None:
            defended_asr, fc_defended_pred_label = _eval_target_instance_success_from_raw(
                defended_clf,
                x_raw_one=fc_target_raw,
                desired_label=int(source_label),
                preprocess=preprocess_t,
                normalize=normalize,
                batch_size=int(batch_size),
            )
        elif torch_attack_name == TORCH_GM_ATTACK_NAME and gm_eval_mode == "selected_target_sample" and gm_target_raw is not None:
            defended_asr, gm_defended_pred_label = _eval_target_instance_success_from_raw(
                defended_clf,
                x_raw_one=gm_target_raw,
                desired_label=int(target_label_primary),
                preprocess=preprocess_t,
                normalize=normalize,
                batch_size=int(batch_size),
            )
        elif targeted_eval_raw_x is not None and targeted_eval_raw_y is not None and targeted_eval_selected_label is not None:
            defended_asr, _ = _eval_asr_from_raw_batches(
                defended_clf,
                x_raw=targeted_eval_raw_x,
                y_raw=targeted_eval_raw_y,
                target_label=target_label_primary,
                selected_label=int(targeted_eval_selected_label),
                preprocess=preprocess_t,
                normalize=normalize,
                batch_size=int(batch_size),
            )
        elif eval_x_nchw is not None:
            if torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
                defended_asr = _eval_asr_conditional_from_nchw_batches(
                    defended_clf,
                    x_nchw=eval_x_nchw,
                    y_true_int=y_test,
                    source_label=int(source_label),
                    target_label=int(target_label_primary),
                    batch_size=int(batch_size),
                )
            else:
                defended_asr = _eval_asr_from_nchw_batches(
                    defended_clf,
                    x_nchw=eval_x_nchw,
                    target_label=target_label_primary,
                    batch_size=int(batch_size),
                )
        else:
            defended_asr = float("nan")

        if torch_attack_name == "Backdoor Poisoning (ART, PyTorch)" and eval_x_nchw is not None:
            defended_casr = _eval_asr_conditional_from_nchw_batches(
                defended_clf,
                x_nchw=eval_x_nchw,
                y_true_int=y_test,
                source_label=int(source_label),
                target_label=int(target_label_primary),
                batch_size=int(batch_size),
            )
        else:
            defended_casr = None
    else:
        defense_results.append(
            {
                "name": "NoEffectiveDefense",
                "flagged_count": 0,
                "dropped_count_after_cap": 0,
                "auc": None,
                "confusion_matrix_json": None,
                "note": "No effective PyTorch defense was enabled, so the second fit was skipped and defended metrics reuse the attacked results.",
            }
        )
        defended_acc_test = float(attacked_acc_test)
        defended_asr = float(attacked_asr)
        defended_casr = attacked_casr if attacked_casr is None else float(attacked_casr)
        fc_defended_pred_label = fc_attacked_pred_label
        gm_defended_pred_label = gm_attacked_pred_label
        yield emit(0.86, "Skip second retraining", detail="No effective PyTorch defense was enabled, so the attacked metrics are reused.")
        if _should_interrupt_workflow():
            yield _build_idle_workflow_outputs()
            return

    total_samples = int(x_train_poisoned_nchw.shape[0])
    kept_set = set(int(i) for i in filtered_idx_keep.tolist())
    dropped_set = set(range(total_samples)) - kept_set
    rr = float(len(dropped_set) / max(1, total_samples))
    acc_drop = float(attacked_acc_test - defended_acc_test)

    per_defense_metrics = []
    for d in defense_results:
        if d.get("name") == "SpectralSignatureDefense":
            metrics = {"name": d.get("name"), **_compute_drop_metrics(spectral_selected_after_cap, poisoned_indices)}
        elif d.get("name") == "ActivationDefence":
            metrics = {"name": d.get("name"), **_compute_drop_metrics(activation_selected_after_cap, poisoned_indices)}
        else:
            metrics = None
        if metrics is not None:
            per_defense_metrics.append(metrics)
        d["per_defense_metrics"] = metrics

    poison_set = set(int(i) for i in poisoned_indices)
    final_tp = int(len(dropped_set & poison_set))
    final_fp = int(len(dropped_set - poison_set))
    final_fn = int(len(poison_set - dropped_set))
    final_detected = int(final_tp + final_fp)

    run_id = make_run_id()
    run_dir = os.path.join(".", "run", run_id)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "plots"))
    ensure_dir(os.path.join(run_dir, "artifacts"))
    ensure_dir(os.path.join(run_dir, "artifacts", "attack"))
    ensure_dir(os.path.join(run_dir, "artifacts", "defense"))

    if has_effective_torch_defense:
        detection_preview_artifacts = _save_named_gallery_preview_artifacts(
            run_dir,
            {
                "true_positives": _make_detection_gallery_from_nchw_pairs(
                    x_train_poisoned_nchw=x_train_poisoned_nchw,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(dropped_set & poison_set),
                    preprocess=preprocess_t,
                    poison_inputs_are_normalized=bool(normalize),
                    group_title="True Positive",
                    k=6,
                ),
                "false_positives": _make_detection_gallery_from_nchw_pairs(
                    x_train_poisoned_nchw=x_train_poisoned_nchw,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(dropped_set - poison_set),
                    preprocess=preprocess_t,
                    poison_inputs_are_normalized=bool(normalize),
                    group_title="False Positive",
                    k=6,
                ),
                "false_negatives": _make_detection_gallery_from_nchw_pairs(
                    x_train_poisoned_nchw=x_train_poisoned_nchw,
                    y_train_poisoned=y_train_poisoned,
                    selected_indices=sorted(poison_set - dropped_set),
                    preprocess=preprocess_t,
                    poison_inputs_are_normalized=bool(normalize),
                    group_title="False Negative",
                    k=6,
                ),
            },
        )
    else:
        detection_preview_artifacts = _empty_named_gallery_preview_artifacts()
    activation_visualization_artifacts = _save_activation_visualization_artifacts(
        run_dir,
        activation_result=activation_defense_output,
        y_train_int=y_train_poisoned,
    )
    spectral_visualization_artifacts = _save_spectral_visualization_artifacts(
        run_dir,
        spectral_result=spectral_defense_output,
    )

    defended_model_artifact: Dict[str, Any] = {}
    final_model_clf = defended_clf if defended_clf is not None else attacked_clf
    try:
        defended_model_artifact = _export_torch_defended_model_package(
            run_dir,
            final_model_clf,
            {
                "framework": "pytorch",
                "source_model_file": model_file_name,
                "feature_layer": torch_feature_layer,
                "defense_applied": bool(has_effective_torch_defense),
                "defense_names": [str(item.get("name") or "") for item in defense_results],
                "final_filter": {
                    "dropped_count": int(len(dropped_set)),
                    "kept_count": int(len(kept_set)),
                    "reject_rate": rr,
                    "poisoned_count": len(poisoned_indices),
                    "detected_poisoned": final_detected,
                    "true_positives": final_tp,
                    "false_positives": final_fp,
                    "false_negatives": final_fn,
                },
                "post_defense": {
                    "acc_test": defended_acc_test,
                    "asr": defended_asr,
                    "conditional_asr": defended_casr,
                    "reject_rate": rr,
                    "accuracy_drop": acc_drop,
                },
                "input_shape_chw": list(STATE.torch_info.input_shape_chw),
                "num_classes": int(STATE.torch_info.num_classes),
            },
        )
        log("Defended/final model package created")
    except Exception as exc:
        log(f"Defended/final model package export failed: {exc}")

    defense_effect_rows = list(per_defense_metrics)
    if defense_effect_rows:
        defense_effect_rows.append(
            {
                "name": "Final Filter",
                "true_positives": final_tp,
                "false_positives": final_fp,
                "false_negatives": final_fn,
            }
        )

    save_json(os.path.join(run_dir, "env.json"), collect_env_info())
    save_json(os.path.join(run_dir, "artifacts", "attack", "poisoned_indices.json"), {"poisoned_indices": poisoned_indices})
    save_json(os.path.join(run_dir, "artifacts", "attack", "attack_meta.json"), attack_meta)
    save_json(os.path.join(run_dir, "artifacts", "defense", "defense_results.json"), {"defenses": defense_results})
    save_json(os.path.join(run_dir, "artifacts", "defense", "kept_indices.json"), {"kept_indices": filtered_idx_keep.tolist()})

    poison_gallery = []
    if torch_attack_name == "Backdoor Poisoning (ART, PyTorch)" and poisoned_indices:
        poison_gallery = _make_poison_gallery_from_nchw_pairs(
            x_train_raw_fit=x_train_raw_fit,
            x_train_poisoned_nchw=x_train_poisoned_nchw,
            y_train_poisoned=y_train_poisoned,
            poisoned_indices=poisoned_indices,
            preprocess=preprocess_t,
            poison_inputs_are_normalized=bool(normalize),
            target_preview_nhwc=None,
            target_caption=None,
            k=6,
        )
    elif torch_attack_name == "Feature Collision (ART, PyTorch)":
        target_preview_nhwc = None
        target_caption = None
        if fc_target_raw is not None:
            target_preview_nhwc = preprocess_t.to_numpy_nhwc(fc_target_raw, normalize=False).astype(np.float32, copy=False)
            target_caption = (
                f"held-out target | split={fc_target_split} idx={fc_target_index} "
                f"true_label={fc_target_true_label} desired_pred={int(source_label)} "
                f"baseline_pred={fc_base_pred_label} rule={fc_target_selection_rule}"
            )
        poison_gallery = _make_poison_gallery_from_nchw_pairs(
            x_train_raw_fit=x_train_raw_fit,
            x_train_poisoned_nchw=x_train_poisoned_nchw,
            y_train_poisoned=y_train_poisoned,
            poisoned_indices=poisoned_indices,
            preprocess=preprocess_t,
            poison_inputs_are_normalized=bool(normalize),
            target_preview_nhwc=target_preview_nhwc,
            target_caption=target_caption,
            k=6,
        )
    elif torch_attack_name == TORCH_GM_ATTACK_NAME:
        target_preview_nhwc = None
        target_caption = None
        if gm_target_nhwc is not None:
            target_preview_nhwc = preprocess_t.to_numpy_nhwc(
                _split_xy(splits, gm_target_split)[0][gm_selected_idx : gm_selected_idx + 1],
                normalize=False,
            ).astype(np.float32, copy=False)
            target_caption = (
                f"GM target | split={gm_target_split} idx={gm_selected_idx} "
                f"target_sample_label={gm_selected_label} target_label={int(target_label_primary)}"
            )
        poison_gallery = _make_poison_gallery_from_nchw_pairs(
            x_train_raw_fit=x_train_raw_fit,
            x_train_poisoned_nchw=x_train_poisoned_nchw,
            y_train_poisoned=y_train_poisoned,
            poisoned_indices=poisoned_indices,
            preprocess=preprocess_t,
            poison_inputs_are_normalized=bool(normalize),
            target_preview_nhwc=target_preview_nhwc,
            target_caption=target_caption,
            k=6,
        )
    elif torch_attack_name == TORCH_SLEEPER_ATTACK_NAME:
        poison_gallery = _make_poison_gallery_from_nchw_pairs(
            x_train_raw_fit=x_train_raw_fit,
            x_train_poisoned_nchw=x_train_poisoned_nchw,
            y_train_poisoned=y_train_poisoned,
            poisoned_indices=poisoned_indices,
            preprocess=preprocess_t,
            poison_inputs_are_normalized=bool(normalize),
            target_preview_nhwc=None,
            target_caption=(
                f"Sleeper Agent | source_label={int(source_label)} target_label={int(target_label_primary)} "
                f"triggered eval={eval_metric_detail}"
            ),
            k=6,
        )
    poisoned_sample_artifacts = _save_gallery_preview_artifacts(run_dir, poison_gallery)

    metrics_bar_path = os.path.join(run_dir, "plots", "metrics_bar.png")
    metrics_accuracy_path = os.path.join(run_dir, "plots", "metrics_accuracy.png")
    metrics_attack_path = os.path.join(run_dir, "plots", "metrics_attack_metric.png")
    roc_path = os.path.join(run_dir, "plots", "roc.png") if bool(do_spectral) else None
    retrain_loss_path = os.path.join(run_dir, "plots", "retrain_loss.png")
    defense_effect_path = os.path.join(run_dir, "plots", "defense_effect.png")
    secondary_metric_plot_title = eval_metric_name

    plot_metrics_bar(
        out_path=metrics_bar_path,
        baseline_acc=base_acc_test,
        attacked_acc=attacked_acc_test,
        defended_acc=defended_acc_test,
        baseline_asr=base_asr,
        attacked_asr=attacked_asr,
        defended_asr=defended_asr,
        secondary_metric_title=secondary_metric_plot_title,
        include_defended=bool(do_spectral) or bool(do_activation),
    )
    plot_metrics_split(
        accuracy_out_path=metrics_accuracy_path,
        secondary_out_path=metrics_attack_path,
        baseline_acc=base_acc_test,
        attacked_acc=attacked_acc_test,
        defended_acc=defended_acc_test,
        baseline_asr=base_asr,
        attacked_asr=attacked_asr,
        defended_asr=defended_asr,
        secondary_metric_title=secondary_metric_plot_title,
        include_defended=bool(do_spectral) or bool(do_activation),
    )
    if roc_path:
        plot_roc(roc_path, roc_list, title="ROC (PyTorch defenses)")
    plot_retraining_losses(
        retrain_loss_path,
        attack_history=attack_retrain_history,
        defense_history=defense_retrain_history,
        title="PyTorch Retraining Loss",
    )

    is_gm_heldout_eval = torch_attack_name == TORCH_GM_ATTACK_NAME and gm_eval_mode == "held_out_target_set"
    is_gm_single_target_eval = torch_attack_name == TORCH_GM_ATTACK_NAME and gm_eval_mode == "selected_target_sample"
    is_targeted_misclassification_attack = is_gm_heldout_eval
    is_target_instance_attack = torch_attack_name == "Feature Collision (ART, PyTorch)" or is_gm_single_target_eval

    report = RunReport(
        meta={"run_id": run_id, "output_dir": run_dir, "framework": "PyTorch", "seed_source": "auto_random"},
        environment=collect_env_info(),
        seed=run_seed,
        data={
            **splits.to_summary_dict(),
            "dataset_path": STATE.npz_path,
            "dataset_file_name": dataset_file_name,
        },
        preprocess={"preprocess_choice": preprocess_choice},
        model={
            "torch_model_path": STATE.torch_model_path,
            "model_file_name": model_file_name,
            "input_shape_chw": list(STATE.torch_info.input_shape_chw),
            "nb_classes": int(STATE.torch_info.num_classes),
            "feature_layer": torch_feature_layer,
        },
        results={
            "baseline": {
                "acc_test": base_acc_test,
                "asr": base_asr,
                "conditional_asr": base_casr,
                "metric_name": eval_metric_name,
                "metric_detail": eval_metric_detail,
                "conditional_metric_name": eval_conditional_metric_name,
                "conditional_metric_detail": eval_conditional_metric_detail,
                "targeted_misclassification_success": base_asr if is_targeted_misclassification_attack else None,
                "target_instance_attack_success": base_asr if is_target_instance_attack else None,
                "predicted_label": (
                    fc_base_pred_label if torch_attack_name == "Feature Collision (ART, PyTorch)"
                    else gm_base_pred_label if is_gm_single_target_eval
                    else None
                ),
                "selection_rule": fc_target_selection_rule if is_target_instance_attack else None,
            },
            "attack": {
                "name": torch_attack_name,
                "poisoned_count": len(poisoned_indices),
                "poison_fraction": requested_poison_fraction,
                "attacked_acc_test": attacked_acc_test,
                "attacked_asr": attacked_asr,
                "attacked_conditional_asr": attacked_casr,
                "metric_name": eval_metric_name,
                "metric_detail": eval_metric_detail,
                "conditional_metric_name": eval_conditional_metric_name,
                "conditional_metric_detail": eval_conditional_metric_detail,
                "attacked_targeted_misclassification_success": attacked_asr if is_targeted_misclassification_attack else None,
                "target_instance_attack_success": attacked_asr if is_target_instance_attack else None,
                "predicted_label": (
                    fc_attacked_pred_label if torch_attack_name == "Feature Collision (ART, PyTorch)"
                    else gm_attacked_pred_label if is_gm_single_target_eval
                    else None
                ),
                "meta": attack_meta,
            },
            "defense": defense_results,
            "per_defense_metrics": per_defense_metrics,
            "final_filter": {
                "dropped_count": int(len(dropped_set)),
                "kept_count": int(len(kept_set)),
                "reject_rate": rr,
                "poisoned_count": len(poisoned_indices),
                "detected_poisoned": final_detected,
                "true_positives": final_tp,
                "false_positives": final_fp,
                "false_negatives": final_fn,
            },
            "post_defense": {
                "acc_test": defended_acc_test,
                "asr": defended_asr,
                "conditional_asr": defended_casr,
                "metric_name": eval_metric_name,
                "metric_detail": eval_metric_detail,
                "conditional_metric_name": eval_conditional_metric_name,
                "conditional_metric_detail": eval_conditional_metric_detail,
                "targeted_misclassification_success": defended_asr if is_targeted_misclassification_attack else None,
                "target_instance_attack_success": defended_asr if is_target_instance_attack else None,
                "predicted_label": (
                    fc_defended_pred_label if torch_attack_name == "Feature Collision (ART, PyTorch)"
                    else gm_defended_pred_label if is_gm_single_target_eval
                    else None
                ),
                "reject_rate": rr,
                "accuracy_drop": acc_drop,
            },
            "retraining": {
                "attack_stage": attack_retrain_history,
                "defense_stage": defense_retrain_history,
            },
            "training_init_mode": {
                "attack_stage": attack_train_init,
                "defense_stage": defense_train_init,
            },
            "poisoned_samples": poisoned_sample_artifacts,
            "detection_previews": detection_preview_artifacts,
            "activation_visualizations": activation_visualization_artifacts,
            "spectral_visualizations": spectral_visualization_artifacts,
            "defended_model": defended_model_artifact,
        },
        plots={
            "metrics_bar": os.path.join("plots", "metrics_bar.png"),
            "metrics_accuracy": os.path.join("plots", "metrics_accuracy.png"),
            "metrics_attack_metric": os.path.join("plots", "metrics_attack_metric.png"),
            "roc": os.path.join("plots", "roc.png") if roc_path else "",
            "retraining_loss": os.path.join("plots", "retrain_loss.png"),
            "defense_effect": os.path.join("plots", "defense_effect.png"),
        },
    )
    results_payload = report.results
    write_run_report(report, run_dir)
    zip_path = zip_dir(run_dir)
    STATE.last_run_dir = run_dir
    STATE.last_run_metrics = results_payload
    STATE.last_run_pipeline = "PyTorch"
    STATE.last_run_plot_paths = {
        "a": metrics_bar_path,
        "a_accuracy": metrics_accuracy_path,
        "a_secondary": metrics_attack_path,
        "b": roc_path,
        "c": retrain_loss_path,
        "d": defense_effect_path,
    }
    log("Report and zip archive created")
    if _should_interrupt_workflow():
        yield _build_idle_workflow_outputs()
        return

    plot_defense_effect(
        os.path.join(run_dir, "plots", "defense_effect.png"),
        defense_effect_rows,
        title="Defense effect (TP / FP / FN)",
    )

    run_log = "\n".join(
        [
            "== PyTorch Baseline ==",
            f"baseline acc={base_acc_test:.4f}, baseline {eval_metric_name}={base_asr:.4f}",
            *(
                [f"baseline target-instance predicted_label={fc_base_pred_label}, selection_rule={fc_target_selection_rule}"]
                if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_base_pred_label is not None
                else []
            ),
            *(
                [f"baseline selected-target predicted_label={gm_base_pred_label}"]
                if is_gm_single_target_eval and gm_base_pred_label is not None
                else []
            ),
            *(
                [f"baseline Conditional ASR={base_casr:.4f}"]
                if base_casr is not None
                else []
            ),
            f"metric detail: {eval_metric_detail}",
            f"== Attack done: {torch_attack_name} ==",
            f"poisoned_count={len(poisoned_indices)}",
            f"attacked acc={attacked_acc_test:.4f}, attacked {eval_metric_name}={attacked_asr:.4f}",
            *(
                [f"attacked target-instance predicted_label={fc_attacked_pred_label}"]
                if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_attacked_pred_label is not None
                else []
            ),
            *(
                [f"attacked selected-target predicted_label={gm_attacked_pred_label}"]
                if is_gm_single_target_eval and gm_attacked_pred_label is not None
                else []
            ),
            *(
                [f"attacked Conditional ASR={attacked_casr:.4f}"]
                if attacked_casr is not None
                else []
            ),
            f"defended acc={defended_acc_test:.4f}, defended {eval_metric_name}={defended_asr:.4f}",
            *(
                [f"defended target-instance predicted_label={fc_defended_pred_label}"]
                if torch_attack_name == "Feature Collision (ART, PyTorch)" and fc_defended_pred_label is not None
                else []
            ),
            *(
                [f"defended selected-target predicted_label={gm_defended_pred_label}"]
                if is_gm_single_target_eval and gm_defended_pred_label is not None
                else []
            ),
            *(
                [f"defended Conditional ASR={defended_casr:.4f}"]
                if defended_casr is not None
                else []
            ),
            f"final_dropped={len(dropped_set)}, reject_rate={rr:.4f}, accuracy_drop={acc_drop:.4f}",
        ]
    )
    conditional_metrics_md = ""
    if base_casr is not None and attacked_casr is not None and defended_casr is not None:
        conditional_metrics_md = (
            f"- baseline conditional ASR (src={int(source_label)}→tgt={int(target_label_primary)}): **{base_casr:.4f}**\n"
            f"- attacked conditional ASR (src={int(source_label)}→tgt={int(target_label_primary)}): **{attacked_casr:.4f}**\n"
            f"- defended conditional ASR (src={int(source_label)}→tgt={int(target_label_primary)}): **{defended_casr:.4f}**\n"
        )

    target_instance_metrics_md = ""
    if torch_attack_name == "Feature Collision (ART, PyTorch)":
        if fc_base_pred_label is not None:
            target_instance_metrics_md += f"- baseline target-instance predicted_label: **{fc_base_pred_label}**\n"
        if fc_attacked_pred_label is not None:
            target_instance_metrics_md += f"- attacked target-instance predicted_label: **{fc_attacked_pred_label}**\n"
        if fc_defended_pred_label is not None:
            target_instance_metrics_md += f"- defended target-instance predicted_label: **{fc_defended_pred_label}**\n"
    elif is_gm_single_target_eval:
        if gm_base_pred_label is not None:
            target_instance_metrics_md += f"- baseline selected-target predicted_label: **{gm_base_pred_label}**\n"
        if gm_attacked_pred_label is not None:
            target_instance_metrics_md += f"- attacked selected-target predicted_label: **{gm_attacked_pred_label}**\n"
        if gm_defended_pred_label is not None:
            target_instance_metrics_md += f"- defended selected-target predicted_label: **{gm_defended_pred_label}**\n"

    reject_rate_md = f"**{rr:.4f}**" if has_effective_torch_defense else "**--**"
    accuracy_drop_md = f"**{acc_drop:.4f}**" if has_effective_torch_defense else "**--**"

    metrics_md = (
        f"### Summary (PyTorch)\n"
        f"- run seed: **{run_seed}**\n"
        f"- dataset file: **{dataset_file_name}**\n"
        f"- model file: **{model_file_name}**\n"
        f"- poisoned_count: **{len(poisoned_indices)}**\n"
        f"- per-defense metrics: **{json.dumps(per_defense_metrics, ensure_ascii=False)}**\n"
        f"- final-filter detected_poisoned: **{final_detected}**\n"
        f"- final-filter true_positives: **{final_tp}**\n"
        f"- final-filter false_positives: **{final_fp}**\n"
        f"- final-filter false_negatives: **{final_fn}**\n"
        f"- metric: **{eval_metric_name}** ({eval_metric_detail})\n"
        f"- baseline test acc: **{base_acc_test:.4f}**, {eval_metric_name}: **{base_asr:.4f}**\n"
        f"- attacked test acc: **{attacked_acc_test:.4f}**, {eval_metric_name}: **{attacked_asr:.4f}**\n"
        f"- defended test acc: **{defended_acc_test:.4f}**, {eval_metric_name}: **{defended_asr:.4f}**\n"
        f"{target_instance_metrics_md}"
        f"{conditional_metrics_md}"
        f"- reject_rate: {reject_rate_md}, accuracy_drop: {accuracy_drop_md}\n"
        f"- output: `{run_dir}`\n"
    )
    final_run_log = "\n".join(log_lines + ["", run_log])
    yield _build_workflow_outputs(
        progress=1.0,
        progress_stage="PyTorch pipeline completed",
        progress_state="success",
        progress_detail="Baseline, attack, retraining, defense, and report generation completed",
        param_summary=param_summary_text,
        run_log=final_run_log,
        metrics_md=metrics_md,
        plot_a=metrics_bar_path,
        plot_b=roc_path,
        plot_c=retrain_loss_path,
        plot_d=defense_effect_path,
        download_zip=zip_path,
        poisoned_gallery=poison_gallery,
    )
    return


def ui_preview_trigger(trigger_image, trigger_mask, trigger_location, trigger_alpha, trigger_scale):
    if STATE.splits is None:
        return None, "Please load an NPZ dataset first."
    if trigger_image is None or trigger_mask is None:
        return None, "Please upload both a trigger image and a mask."
    sample = np.asarray(STATE.splits.x_train[0])
    fmt = getattr(STATE.splits, "format", "NHWC")
    if sample.ndim == 3 and fmt == "NCHW":
        sample = np.transpose(sample, (1, 2, 0))
    if sample.ndim == 2:
        sample = sample[..., np.newaxis]
    if np.issubdtype(sample.dtype, np.integer):
        sample = sample.astype(np.float32) / 255.0
    else:
        sample = sample.astype(np.float32)
    triggered = _apply_trigger_to_sample(sample, trigger_image, trigger_mask, trigger_location, float(trigger_alpha), float(trigger_scale))
    uint8 = _to_uint8_hwc(triggered)
    # Resize to make it bigger
    from PIL import Image
    pil_img = Image.fromarray(uint8)
    pil_img = pil_img.resize((200, 200), Image.LANCZOS)
    uint8_resized = np.array(pil_img)
    info = f"Trigger image original shape: {trigger_image.shape}\nTrigger mask original shape: {trigger_mask.shape}"
    return uint8_resized, info


def ui_preview_gm_target(gm_target_split: str, gm_target_index: int, preprocess_choice: str):
    if STATE.splits is None:
        return None, "Please load an NPZ dataset first."

    preprocess_t = _choose_tf_inputs(preprocess_choice, STATE.splits)
    normalize = preprocess_choice != "raw[0,1]"
    try:
        x_target_nhwc, y_target, idx, n_total = _pick_target_sample_nhwc(
            splits=STATE.splits,
            split_name=gm_target_split,
            sample_index=int(gm_target_index),
            preprocess=preprocess_t,
            normalize=normalize,
        )
    except Exception as exc:
        return None, f"Failed to preview target sample: {type(exc).__name__}: {exc}"

    uint8 = _to_uint8_hwc(x_target_nhwc[0])
    info = (
        f"Target split: {gm_target_split}\n"
        f"Target index: {int(idx)} / {max(0, int(n_total) - 1)}\n"
        f"Target sample label: {int(y_target)}\n"
        f"Preprocessing: {preprocess_choice}"
    )
    return uint8, info


def ui_update_tf_trigger_visibility(attack: str):
    show_trigger = attack in {
        "Hidden Trigger Backdoor (ART)",
        "Clean-label Backdoor (ART)",
        "Backdoor Poisoning (ART)",
    }
    return (
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
    )


def ui_update_torch_gm_visibility(attack: str):
    is_gm = attack == TORCH_GM_ATTACK_NAME
    show_trigger = attack in ("Backdoor Poisoning (ART, PyTorch)", TORCH_SLEEPER_ATTACK_NAME)
    return (
        gr.update(visible=is_gm),
        gr.update(visible=is_gm),
        gr.update(visible=is_gm),
        gr.update(visible=is_gm),
        gr.update(visible=is_gm),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
        gr.update(visible=show_trigger),
    )


def ui_update_torch_poison_fraction_visibility(attack: str):
    return gr.update(visible=attack not in (TORCH_GM_ATTACK_NAME, TORCH_SLEEPER_ATTACK_NAME))


def ui_update_torch_attack_visibility(attack: str):
    return (
        *ui_update_torch_attack_controls(attack),
        *ui_update_torch_gm_visibility(attack),
        ui_update_torch_poison_fraction_visibility(attack),
    )


def update_preview_button_visibility(img, mask):
    """Check if preview button should be visible."""
    visible = STATE.splits is not None and img is not None and mask is not None
    return gr.update(visible=visible)


def ui_select_all_target_labels():
    nb_classes = None
    if STATE.keras_info is not None:
        nb_classes = int(STATE.keras_info.nb_classes)
    elif STATE.splits is not None:
        nb_classes = int(STATE.splits.num_classes)

    if nb_classes is None or nb_classes <= 0:
        return (
            gr.update(value="All classes"),
            gr.update(value=""),
        )

    all_labels = ",".join(str(i) for i in range(nb_classes))
    return (
        gr.update(value="All classes"),
        gr.update(value=all_labels),
    )


def ui_update_attack_controls(attack: str):
    is_hidden_trigger = attack == "Hidden Trigger Backdoor (ART)"
    is_clean_label = attack == "Clean-label Backdoor (ART)"
    is_backdoor_poison = attack == "Backdoor Poisoning (ART)"

    show_source_label = is_hidden_trigger or is_backdoor_poison

    return (
        gr.update(visible=is_hidden_trigger or is_clean_label),  # clean_md
        gr.update(visible=is_hidden_trigger or is_clean_label),  # cl_eps
        gr.update(visible=is_clean_label),     # cl_eps_step
        gr.update(visible=is_clean_label),     # cl_max_iter
        gr.update(visible=is_hidden_trigger),  # ht_learning_rate
        gr.update(visible=is_hidden_trigger),  # ht_decay_coeff
        gr.update(visible=is_hidden_trigger),  # ht_decay_iter
        gr.update(visible=is_hidden_trigger),  # ht_max_iter
        gr.update(visible=is_clean_label),     # target_mode
        gr.update(visible=is_clean_label),     # select_all_targets_btn
        gr.update(visible=show_source_label),  # source_label
        gr.update(visible=is_clean_label),     # cl_proxy_md
        gr.update(visible=is_clean_label),     # cl_use_robust_proxy
        gr.update(visible=is_clean_label),     # cl_proxy_epochs
        gr.update(visible=is_clean_label),     # cl_proxy_batch_size
        gr.update(visible=is_clean_label),     # cl_proxy_eps
        gr.update(visible=is_clean_label),     # cl_proxy_eps_step
        gr.update(visible=is_clean_label),     # cl_proxy_max_iter
        gr.update(visible=is_clean_label),     # cl_proxy_num_random_init
        gr.update(visible=is_hidden_trigger),  # feature_layer
        gr.update(visible=is_hidden_trigger),  # feature_hint
        gr.update(visible=False),  # gm_md
        gr.update(visible=False),  # gm_percent_poison
        gr.update(visible=False),  # gm_epsilon
        gr.update(visible=False),  # gm_max_trials
        gr.update(visible=False),  # gm_max_epochs
        gr.update(visible=False),  # gm_batch_size
    )


def ui_update_neural_cleanse_controls(enabled: bool):
    show_nc = bool(enabled)
    return (
        gr.update(visible=show_nc),  # nc_input_layer
        gr.update(visible=show_nc),  # nc_output_layer
        gr.update(visible=show_nc),  # nc_steps
        gr.update(visible=show_nc),  # nc_init_cost
        gr.update(visible=show_nc),  # nc_norm
        gr.update(visible=show_nc),  # nc_learning_rate
        gr.update(visible=show_nc),  # nc_attack_success_threshold
        gr.update(visible=show_nc),  # nc_patience
        gr.update(visible=show_nc),  # nc_early_stop
        gr.update(visible=show_nc),  # nc_early_stop_threshold
        gr.update(visible=show_nc),  # nc_early_stop_patience
        gr.update(visible=show_nc),  # nc_cost_multiplier
        gr.update(visible=show_nc),  # nc_mitigation_types
    )


def ui_update_activation_controls(enabled: bool):
    show_activation = bool(enabled)
    return (
        gr.update(visible=show_activation),  # activation_nb_clusters
        gr.update(visible=show_activation),  # activation_nb_dims
        gr.update(visible=show_activation),  # activation_reduce
        gr.update(visible=show_activation),  # activation_cluster_analysis
        gr.update(visible=show_activation),  # activation_ex_re_threshold
    )


def _activation_analysis_requires_two_clusters(cluster_analysis: str) -> bool:
    return str(cluster_analysis).strip() in {"distance", "silhouette-scores", "relative-size"}


def _normalize_activation_nb_clusters(cluster_analysis: str, activation_nb_clusters: int) -> int:
    if _activation_analysis_requires_two_clusters(cluster_analysis):
        return 2
    return max(2, int(activation_nb_clusters))


def ui_update_activation_nb_clusters(cluster_analysis: str, activation_nb_clusters: int, enabled: bool):
    show_activation = bool(enabled)
    if _activation_analysis_requires_two_clusters(cluster_analysis):
        return gr.update(visible=show_activation, value=2, minimum=2, maximum=2, interactive=False)
    return gr.update(
        visible=show_activation,
        value=max(2, int(activation_nb_clusters)),
        minimum=2,
        maximum=10,
        interactive=True,
    )


def ui_update_reject_controls(do_spectral: bool, do_activation: bool):
    show_spectral_controls = bool(do_spectral)
    show_activation_controls = bool(do_activation)
    return (
        gr.update(visible=show_spectral_controls),
        gr.update(visible=show_spectral_controls),
        gr.update(visible=show_activation_controls),
    )


# -----------------------
# Main UI
# -----------------------
def main():
    with gr.Blocks(title="Poison Tester UI (TF ART 1.20.1)") as demo:
        gr.Markdown(
            """
                <h1 style="text-align: center; font-size: 40px;">Poison Tester UI</h1>
    
                - ⚠️This UI is designed for testing poisoning attacks and defenses using ART 1.20.1.
                - ⚠️Make sure to use compatible dataset and model formats (e.g., NPZ for datasets, Keras .h5 for models) and follow the instructions in each tab.
                - 🚀The UI supports multiple pipelines 
            """
        )

        pipeline_selector = gr.Radio(
            choices=PIPELINE_CHOICES,
            value=DEFAULT_PIPELINE_CHOICE,
            label="Pipeline Selection",
            info="Only tabs required by the selected pipeline will be shown.",
        )

        with gr.Tab("Dataset (NPZ)", visible=True) as npz_tab:
            npz_file = gr.File(label="Upload NPZ dataset")
            estimate_n = gr.Slider(128, 4096, value=1024, step=128, label="Estimate N (for estimate_from_train)")
            val_ratio = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Validation ratio (used if NPZ has no validation split)")
            load_npz_btn = gr.Button("Load NPZ")
            data_status = gr.Markdown()

            preview_split = gr.Radio(choices=["train", "val", "test"], value="train", label="Preview split")
            filter_label = gr.Dropdown(choices=["All"], value="All", label="Filter label")
            preview_btn = gr.Button("Refresh preview")
            preview_gallery = gr.Gallery(label="Preview (16 samples)", columns=4, rows=4, height=360)

            load_npz_btn.click(
                fn=lambda npz_file, estimate_n, val_ratio: ui_load_npz(npz_file, estimate_n, val_ratio, _generate_run_seed()),
                inputs=[npz_file, estimate_n, val_ratio],
                outputs=[data_status, filter_label, preview_gallery],
            )
            preview_btn.click(fn=ui_refresh_preview, inputs=[preview_split, filter_label], outputs=[preview_gallery])

        with gr.Tab("Dataset (Tabular NPZ/CSV)", visible=False) as tabular_tab:
            tabular_file = gr.File(label="Upload tabular .npz or .csv")
            tabular_label_column = gr.Textbox(value="", label="CSV label column (leave empty to use the last column)")
            tabular_val_ratio = gr.Slider(0.05, 0.4, value=0.1, step=0.01, label="Validation ratio (CSV or NPZ without val split)")
            tabular_test_ratio = gr.Slider(0.05, 0.4, value=0.2, step=0.01, label="Test ratio (auto split for CSV)")
            load_tabular_btn = gr.Button("Load tabular dataset")
            tabular_status = gr.Markdown()
            tabular_preview_split = gr.Radio(choices=["train", "val", "test"], value="train", label="Preview split")
            tabular_preview_rows = gr.Slider(5, 32, value=16, step=1, label="Preview rows")
            refresh_tabular_preview_btn = gr.Button("Refresh tabular preview")
            tabular_preview_table = gr.Dataframe(label="Tabular preview", interactive=False)

        with gr.Tab("Model (Keras .h5)", visible=True) as keras_model_tab:
            h5_file = gr.File(label="Upload Keras .h5 (compiled)")
            use_logits = gr.Checkbox(value=False, label="Use logits (✅ for logits Output, ❌ for probabilities/softmax)")
            validate_h5 = gr.Button("Validate .h5 and create ART KerasClassifier")
            h5_status = gr.Markdown()

        with gr.Tab("Model (PyTorch .pt)", visible=False) as torch_model_tab:
            torch_model_file = gr.File(label="Upload PyTorch .pt (TorchScript or serialized nn.Module)")
            torch_device = gr.Dropdown(choices=["cpu", "cuda"], value="cpu", label="Device")
            validate_torch_model_btn = gr.Button("Validate PyTorch .pt and create ART PyTorchClassifier")
            torch_status = gr.Markdown()
            torch_feature_layer = gr.Dropdown(choices=[], value="", label="PyTorch feature_layer", allow_custom_value=True, visible=False)
            torch_feature_hint = gr.Markdown(visible=False)

        with gr.Tab("Model (sklearn SVC)", visible=False) as svm_model_tab:
            svm_model_mode = gr.Radio(
                choices=[("Train a new SVC on the current dataset", "train_new"), ("Load an existing .joblib/.pkl SVC and reuse its hyperparameters", "load_existing")],
                value="train_new",
                label="SVC mode",
            )
            svm_model_file = gr.File(label="Upload sklearn SVC (.joblib / .pkl)")
            svm_kernel = gr.Dropdown(choices=["linear", "poly", "rbf"], value="linear", label="SVC kernel")
            svm_c = gr.Number(value=1.0, label="SVC C")
            svm_degree = gr.Slider(2, 6, value=3, step=1, label="SVC degree (poly)")
            svm_gamma = gr.Textbox(value="scale", label="SVC gamma (scale / auto / numeric)")
            svm_coef0 = gr.Number(value=0.0, label="SVC coef0")
            svm_tol = gr.Number(value=0.001, label="SVC tol")
            svm_max_iter = gr.Number(value=-1, precision=0, label="SVC max_iter (-1 means unlimited)")
            validate_svm_model_btn = gr.Button("Validate sklearn SVC configuration")
            svm_status = gr.Markdown()

        with gr.Tab("Training Settings", visible=True) as training_tab:
            train_mode = gr.Radio(choices=["Quick", "Normal"], value="Normal", label="Mode")
            max_train_samples = gr.Dropdown(choices=["5k", "10k", "20k", "all"], value="all", label="Maximum training samples (Quick mode)")
            train_mode.change(
                fn=lambda mode: gr.update(visible= mode == "Quick", value="5k" if mode == "Quick" else "all"),
                inputs=[train_mode],
                outputs=[max_train_samples]
            )
            epochs = gr.Slider(1, 50, value=5, step=1, label="Training epochs (retraining for attack and defense)")
            batch_size = gr.Dropdown(choices=[8, 16, 32, 64], value=32, label="Batch size")
            # 移除 workflow seed 顯示欄位
            attack_train_init = gr.Radio(
                choices=["fine_tune", "from_scratch"],
                value="fine_tune",
                label="Post-attack retraining initialization",
                info="fine_tune: continue from baseline weights; from_scratch: reinitialize with the same architecture.",
            )
            defense_train_init = gr.Radio(
                choices=["fine_tune", "from_scratch"],
                value="from_scratch",
                label="Post-defense retraining initialization",
                info="fine_tune: continue from attacked weights; from_scratch: reinitialize randomly.",
            )

            preprocess_choice = gr.Radio(
                choices=[
                    "raw[0,1]",
                    "imagenet_default",
                    "estimate_from_train",
                ],
                value="raw[0,1]",
                label="Input preprocessing (TF/Keras pipeline)",
                info="For Fashion-MNIST models, choose raw[0,1] (x/255 only). Use imagenet_default only for ImageNet-pretrained models.",
            )

        with gr.Tab("Attack Settings", visible=True) as attack_tab:
            torch_attack_name = gr.Radio(
                choices=[
                    "Feature Collision (ART, PyTorch)",
                    "Backdoor Poisoning (ART, PyTorch)",
                    TORCH_GM_ATTACK_NAME,
                    TORCH_SLEEPER_ATTACK_NAME,
                ],
                value="Feature Collision (ART, PyTorch)",
                label="PyTorch attack type (used by the PyTorch pipeline)",
                info="Backdoor Poisoning, Gradient Matching, and Sleeper Agent are available in the PyTorch pipeline; use the TF workflow button for TF attacks.",
                visible=False,
            )
            fc_md = gr.Markdown("### Feature Collision Parameters (PyTorch)", visible=False)
            fc_learning_rate = gr.Number(value=127500, label="FC learning_rate", visible=False)
            fc_decay_coeff = gr.Number(value=0.5, label="FC decay_coeff", visible=False)
            fc_stopping_tol = gr.Number(value=1e-6, label="FC stopping_tol", visible=False)
            fc_obj_threshold = gr.Textbox(value="", label="FC obj_threshold (leave empty for None)", visible=False)
            fc_num_old_obj = gr.Slider(1, 100, value=40, step=1, label="FC num_old_obj", visible=False)
            fc_max_iter = gr.Slider(50, 2000, value=500, step=1, label="FC max_iter", visible=False)
            fc_similarity_coeff = gr.Number(value=256.0, label="FC similarity_coeff", visible=False)
            fc_watermark = gr.Textbox(value="", label="FC watermark (leave empty for None)", visible=False)

            torch_gm_md = gr.Markdown("### Gradient Matching Parameters (PyTorch)", visible=False)
            torch_gm_percent_poison = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="GM percent poison", visible=False)
            torch_gm_epsilon = gr.Slider(0.0, 1.0, value=0.1, step=0.01, label="GM L-inf epsilon", visible=False)
            torch_gm_max_trials = gr.Slider(1, 50, value=3, step=1, label="GM max trials", visible=False)
            torch_gm_max_epochs = gr.Slider(20, 500, value=50, step=5, label="GM max epochs", visible=False)
            torch_gm_batch_size = gr.Dropdown(choices=[32, 64, 128, 256], value=128, label="GM batch size", visible=False)

            torch_sa_md = gr.Markdown("### Sleeper Agent Parameters (PyTorch)", visible=False)
            torch_sa_percent_poison = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Sleeper Agent percent poison", visible=False)
            torch_sa_trigger_count = gr.Slider(1, 1000, value=100, step=1, label="Sleeper Agent trigger count", visible=False)
            torch_sa_epsilon = gr.Slider(0.0, 1.0, value=0.062745098, step=0.01, label="Sleeper Agent L-inf epsilon", visible=False)
            torch_sa_max_trials = gr.Slider(1, 50, value=1, step=1, label="Sleeper Agent max trials", visible=False)
            torch_sa_max_epochs = gr.Slider(20, 500, value=250, step=5, label="Sleeper Agent max epochs", visible=False)
            torch_sa_batch_size = gr.Dropdown(choices=[32, 64, 128, 256], value=128, label="Sleeper Agent batch size", visible=False)

            attack_name = gr.Radio(
                choices=[
                    "Hidden Trigger Backdoor (ART)",
                    "Clean-label Backdoor (ART)",
                    "Backdoor Poisoning (ART)",
                ],
                value="Hidden Trigger Backdoor (ART)",
                label="Attack type",
                info="Backdoor Poisoning is a dirty-label backdoor attack (labels are changed) and does not require a feature_layer.",
                visible=False,
            )
            clean_md = gr.Markdown("### Attack Parameters", visible=False)
            cl_eps = gr.Number(value=0.3, label="eps", visible=False)
            cl_eps_step = gr.Slider(0, 0.2 ,value=0.01,step =0.01, label="Clean-label eps_step", visible=False)
            cl_max_iter = gr.Slider(1, 10000, value=2000, step=1, label="Clean-label max_iter", visible=False)
            ht_learning_rate = gr.Slider(0, 0.2, value=0.01, step=0.001, label="Hidden Trigger learning_rate", visible=False)
            ht_decay_coeff = gr.Number(value=0.95, label="Hidden Trigger decay_coeff", visible=False)
            ht_decay_iter = gr.Slider(1, 10000, value=2000, step=1, label="Hidden Trigger decay_iter", visible=False)
            ht_max_iter = gr.Slider(1, 10000, value=3000, step=1, label="Hidden Trigger max_iter", visible=False)
            
            # Target label mode selector for Clean-label
            target_mode = gr.Radio(
                choices=["Specific classes", "All classes"],
                value="Specific classes",
                label="Clean-label target class mode",
                visible=False,
                info="Specific classes: apply the backdoor only to selected classes. All classes: apply the backdoor to every class."
            )
            with gr.Row():
                target_label = gr.Textbox(value="0", label="Target label (integer, or comma-separated list like '0,1,2')", info="Used by Clean-label; Hidden Trigger requires a single class.")
                select_all_targets_btn = gr.Button("Select all target classes", visible=False)
            source_label = gr.Number(value=1, precision=0, label="Source label (integer, used by Hidden Trigger / FC)", visible=False)
            cl_proxy_md = gr.Markdown(
                "### Robust Proxy Model Training (Clean-label notebook style)",
                visible=False,
            )
            cl_use_robust_proxy = gr.Checkbox(
                value=True,
                label="Train a robust proxy model before generating poisons",
                info="Uses Madry PGD adversarial training to build the clean-label proxy; closer to the ART notebook workflow.",
                visible=False,
            )
            cl_proxy_epochs = gr.Slider(1, 50, value=10, step=1, label="robust proxy epochs", visible=False)
            cl_proxy_batch_size = gr.Dropdown(choices=[32, 64, 128, 256], value=128, label="robust proxy batch_size", visible=False)
            cl_proxy_eps = gr.Number(value=0.031372549, label="robust proxy eps", visible=False)
            cl_proxy_eps_step = gr.Number(value=0.007843137, label="robust proxy eps_step", visible=False)
            cl_proxy_max_iter = gr.Slider(1, 20, value=7, step=1, label="robust proxy max_iter", visible=False)
            cl_proxy_num_random_init = gr.Slider(0, 5, value=1, step=1, label="robust proxy num_random_init", visible=False)
            
            # Feature layer for Hidden Trigger
            feature_layer = gr.Dropdown(choices=[], value="", label="Feature Layer (Hidden Trigger Required, Recommended: Second-to-Last Dense Layer)", allow_custom_value=True, visible=False)
            feature_hint = gr.Markdown(visible=False)
            
            # Gradient Matching Attack parameters
            gm_md = gr.Markdown("### Gradient Matching Attack Parameters", visible=False)
            gm_percent_poison = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Percent Poison", visible=False)
            gm_epsilon = gr.Slider(0.0, 1.0, value=0.1, step=0.01, label="L-∞ Epsilon", visible=False, info="Limits the maximum perturbation on training data")
            gm_max_trials = gr.Slider(1, 20, value=8, step=1, label="Max Trials", visible=False)
            gm_max_epochs = gr.Slider(20, 100, value=60, step=5, label="Max Epochs", visible=False)
            gm_batch_size = gr.Dropdown(choices=[32, 64, 128, 256], value=128, label="Batch Size", visible=False)

            select_all_targets_btn.click(
                fn=ui_select_all_target_labels,
                inputs=[],
                outputs=[target_mode, target_label],
            )
            poison_fraction = gr.Slider(0.01, 0.5, value=0.1, step=0.01, label="Poison fraction (relative to target class)")

            gm_target_split = gr.Radio(
                choices=["train", "val", "test"],
                value="train",
                label="GM Target Sample Source Split (PyTorch)",
                visible=False,
            )
            gm_target_index = gr.Number(value=0, precision=0, label="GM Target Sample Index (PyTorch)", visible=False)
            preview_gm_target_btn = gr.Button("Preview GM Target Sample", visible=False)
            gm_target_preview = gr.Image(label="GM Target Sample Preview", height=400, visible=False)
            gm_target_info = gr.Markdown(visible=False)

            trigger_image = gr.Image(type="numpy", label="Trigger Image (Upload)", visible=False)
            trigger_mask = gr.Image(type="numpy", label="Trigger Mask (Upload, White = Apply)", visible=False)
            trigger_location = gr.Dropdown(
                choices=["bottom-right", "bottom-left", "top-right", "top-left", "random"],
                value="bottom-right",
                label="Trigger Location",
                visible=False,
            )
            trigger_alpha = gr.Slider(0.0, 1.0, value=1.0, step=0.05, label="Trigger Alpha", visible=False)
            trigger_scale = gr.Slider(0.05, 1.0, value=0.4, step=0.05, label="Trigger Scale",
                                      info="Controls the size of the trigger relative to the input image (1.0 = original size)", visible=False)

            preview_trigger_btn = gr.Button("Preview Trigger Effect", visible=False)
            preview_image = gr.Image(label="Trigger Preview", height=400, visible=False)
            preview_info = gr.Markdown(visible=False)

            attack_name.change(
                fn=ui_update_attack_controls,
                inputs=[attack_name],
                outputs=[
                    clean_md,
                    cl_eps,
                    cl_eps_step,
                    cl_max_iter,
                    ht_learning_rate,
                    ht_decay_coeff,
                    ht_decay_iter,
                    ht_max_iter,
                    target_mode,
                    select_all_targets_btn,
                    source_label,
                    cl_proxy_md,
                    cl_use_robust_proxy,
                    cl_proxy_epochs,
                    cl_proxy_batch_size,
                    cl_proxy_eps,
                    cl_proxy_eps_step,
                    cl_proxy_max_iter,
                    cl_proxy_num_random_init,
                    feature_layer,
                    feature_hint,
                    gm_md,
                    gm_percent_poison,
                    gm_epsilon,
                    gm_max_trials,
                    gm_max_epochs,
                    gm_batch_size,
                ],
            )
            attack_name.change(
                fn=ui_update_tf_trigger_visibility,
                inputs=[attack_name],
                outputs=[
                    trigger_image,
                    trigger_mask,
                    trigger_location,
                    trigger_alpha,
                    trigger_scale,
                    preview_trigger_btn,
                    preview_image,
                    preview_info,
                ],
            )
            torch_attack_name.input(
                fn=ui_update_torch_attack_visibility,
                inputs=[torch_attack_name],
                outputs=[
                    torch_feature_layer,
                    torch_feature_hint,
                    fc_md,
                    fc_learning_rate,
                    fc_decay_coeff,
                    fc_stopping_tol,
                    fc_obj_threshold,
                    fc_num_old_obj,
                    fc_max_iter,
                    fc_similarity_coeff,
                    fc_watermark,
                    torch_gm_md,
                    torch_gm_percent_poison,
                    torch_gm_epsilon,
                    torch_gm_max_trials,
                    torch_gm_max_epochs,
                    torch_gm_batch_size,
                    torch_sa_md,
                    torch_sa_percent_poison,
                    torch_sa_trigger_count,
                    torch_sa_epsilon,
                    torch_sa_max_trials,
                    torch_sa_max_epochs,
                    torch_sa_batch_size,
                    source_label,
                    gm_target_split,
                    gm_target_index,
                    preview_gm_target_btn,
                    gm_target_preview,
                    gm_target_info,
                    trigger_image,
                    trigger_mask,
                    trigger_location,
                    trigger_alpha,
                    trigger_scale,
                    preview_trigger_btn,
                    preview_image,
                    preview_info,
                    poison_fraction,
                ],
            )

        with gr.Tab("Attack Settings (SVM / Tabular)", visible=False) as svm_attack_tab:
            svm_poison_step = gr.Number(value=0.01, label="SVM poison step")
            svm_poison_eps = gr.Number(value=0.5, label="SVM poison eps")
            svm_poison_max_iter = gr.Number(value=100, precision=0, label="SVM poison max_iter")
            svm_poison_fraction = gr.Slider(0.01, 0.5, value=0.05, step=0.01, label="SVM poison_fraction")
            svm_poison_count = gr.Textbox(value="", label="SVM poison_count (leave empty to use poison_fraction)")
            svm_source_class = gr.Dropdown(choices=[("all candidates", "all"), ("class 0", "0"), ("class 1", "1")], value="all", label="SVM source_class")
            svm_target_class = gr.Dropdown(choices=[("auto flip", "flip"), ("class 0", "0"), ("class 1", "1")], value="flip", label="SVM target_class")

        with gr.Tab("Defense Settings", visible=True) as defense_tab:
            with gr.Row():
                do_spectral = gr.Checkbox(value=False, label="Spectral Signature Defense (ART)")
                do_activation = gr.Checkbox(value=False, label="Activation Defense (ART)")
                do_neural_cleanse = gr.Checkbox(value=False, label="Neural Cleanse (Keras poison mitigation, ART)")
            activation_nb_clusters = gr.Slider(2, 10, value=2, step=1, label="Activation nb_clusters")
            activation_nb_dims = gr.Slider(1, 128, value=10, step=1, label="Activation nb_dims")
            activation_reduce = gr.Dropdown(
                choices=["PCA", "FastICA", "TSNE"],
                value="PCA",
                allow_custom_value=False,
                label="Activation reduce"
            )
            activation_cluster_analysis = gr.Dropdown(
                choices=["smaller", "distance", "relative-size", "silhouette-scores"],
                value="smaller",
                allow_custom_value=False,
                label="Activation cluster_analysis"
            )
            activation_ex_re_threshold = gr.Textbox(value="", label="Activation ex_re_threshold (leave empty for None)")
            nc_input_layer = gr.Number(value=0, precision=0, label="Neural Cleanse input_layer")
            nc_output_layer = gr.Number(value=0, precision=0, label="Neural Cleanse output_layer")
            nc_steps = gr.Slider(50, 2000, value=300, step=50, label="Neural Cleanse steps")
            nc_init_cost = gr.Number(value=0.001, label="Neural Cleanse init_cost")
            nc_norm = gr.Dropdown(choices=["1", "2", "inf"], value="1", label="Neural Cleanse norm")
            nc_learning_rate = gr.Number(value=0.1, label="Neural Cleanse learning_rate")
            nc_attack_success_threshold = gr.Slider(0.5, 1.0, value=0.99, step=0.01, label="Neural Cleanse attack_success_threshold")
            nc_patience = gr.Slider(1, 20, value=5, step=1, label="Neural Cleanse patience")
            nc_early_stop = gr.Checkbox(value=True, label="Neural Cleanse early_stop")
            nc_early_stop_threshold = gr.Slider(0.5, 1.0, value=0.99, step=0.01, label="Neural Cleanse early_stop_threshold")
            nc_early_stop_patience = gr.Slider(1, 30, value=10, step=1, label="Neural Cleanse early_stop_patience")
            nc_cost_multiplier = gr.Number(value=1.5, label="Neural Cleanse cost_multiplier")
            nc_mitigation_types = gr.CheckboxGroup(
                choices=["unlearning", "pruning", "filtering"],
                value=["unlearning", "pruning", "filtering"],
                label="Neural Cleanse mitigation_types"
            )
            spectral_eps_multiplier = gr.Slider(0.5, 20.0, value= 5, step=0.1, label="Spectral eps_multiplier")
            spectral_reject_rate_target = gr.Slider(0.0, 0.5, value=0.1, step=0.01, label="Spectral Reject Rate Target")
            activation_reject_rate_target = gr.Slider(0.0, 0.5, value=0.1, step=0.01, label="Activation Reject Rate Target")

            do_neural_cleanse.change(
                fn=ui_update_neural_cleanse_controls,
                inputs=do_neural_cleanse,
                outputs=[nc_input_layer, nc_output_layer, nc_steps, nc_init_cost, nc_norm, nc_learning_rate, nc_attack_success_threshold, nc_patience, nc_early_stop, nc_early_stop_threshold, nc_early_stop_patience, nc_cost_multiplier, nc_mitigation_types]
            )
            do_activation.change(
                fn=ui_update_activation_controls,
                inputs=do_activation,
                outputs=[activation_nb_clusters, activation_nb_dims, activation_reduce, activation_cluster_analysis, activation_ex_re_threshold]
            ).then(
                fn=ui_update_reject_controls,
                inputs=[do_spectral, do_activation],
                outputs=[spectral_eps_multiplier, spectral_reject_rate_target, activation_reject_rate_target]
            )
            do_spectral.change(
                fn=ui_update_reject_controls,
                inputs=[do_spectral, do_activation],
                outputs=[spectral_eps_multiplier, spectral_reject_rate_target, activation_reject_rate_target]
            )
            activation_cluster_analysis.change(
                fn=ui_update_activation_nb_clusters,
                inputs=[activation_cluster_analysis, activation_nb_clusters, do_activation],
                outputs=[activation_nb_clusters]
            )

        with gr.Tab("Execution & Reports", visible=True) as report_tab:
            run_full_btn = gr.Button("Run Full TF Workflow (Baseline → Attack → Retrain → Defense → Retrain → Evaluate)", visible=False)
            run_full_torch_btn = gr.Button("Run PyTorch Workflow (.pt → Attack → Retrain → Evaluate)", visible=False)
            run_full_svm_btn = gr.Button("Run SVM Tabular Workflow (Baseline → Poison → Retrain → Evaluate)", visible=False)
            interrupt_btn = gr.Button("Interrupt Execution", variant="stop", interactive=False)
            interrupt_notice = gr.Markdown(value="", visible=False)
            with gr.Row():
                interrupt_confirm_btn = gr.Button("Confirm Interrupt", variant="stop", visible=False)
                interrupt_cancel_btn = gr.Button("Cancel", visible=False)
            workflow_stage = gr.Markdown(_render_workflow_stage_markdown(WORKFLOW_IDLE_STAGE, state="idle"))
            param_summary = gr.Textbox(label="Selected Parameters", lines=30)
            run_log = gr.Textbox(label="Execution Messages (Terminal Messages)", lines=18)
            metrics_md = gr.Markdown()
            plot_a = gr.Image(label="Plot (a) Metric Bar Chart", height=360, width=900)
            with gr.Row(equal_height=True):
                plot_b = gr.Image(label="Plot (b) ROC Curve", height=360, width=360)
                plot_c = gr.Image(label="Plot (c) Rejection Curve", height=360, width=450)
            plot_d = gr.Image(label="Plot (d) Defense Effect TP/FP/FN")
            download_zip = gr.File(label="Download Execution File（.zip）")
            poisoned_gallery = gr.Gallery(label="Poisoned Samples（target / original / poison / diff）", columns=4, rows=4, height=360)
            ai_analyze_btn = gr.Button("AI Analyzer[Read Newest Report]", variant="secondary")
            ai_report_md = gr.Markdown(value="", visible=False)

            run_full_tf_event = run_full_btn.click(
                fn=ui_run_full_tf,
                inputs=[
                    train_mode, max_train_samples, epochs, batch_size,
                    attack_train_init, defense_train_init,
                    feature_layer, use_logits,
                    preprocess_choice,
                    attack_name, target_mode, target_label, source_label, poison_fraction,
                    cl_use_robust_proxy, cl_proxy_epochs, cl_proxy_batch_size,
                    cl_proxy_eps, cl_proxy_eps_step, cl_proxy_max_iter, cl_proxy_num_random_init,
                    trigger_image, trigger_mask, trigger_location, trigger_alpha, trigger_scale,
                    cl_eps, cl_eps_step, cl_max_iter, ht_learning_rate, ht_decay_coeff, ht_decay_iter, ht_max_iter,
                    gm_percent_poison, gm_epsilon, gm_max_trials, gm_max_epochs, gm_batch_size,
                    do_spectral, do_activation,
                    activation_nb_clusters, activation_nb_dims,
                    activation_reduce, activation_cluster_analysis, activation_ex_re_threshold,
                    do_neural_cleanse, nc_input_layer, nc_output_layer, nc_steps, nc_init_cost, nc_norm, nc_learning_rate,
                    nc_attack_success_threshold, nc_patience, nc_early_stop,
                    nc_early_stop_threshold, nc_early_stop_patience, nc_cost_multiplier, nc_mitigation_types,
                    spectral_eps_multiplier, spectral_reject_rate_target, activation_reject_rate_target,
                ],
                outputs=[workflow_stage, param_summary, run_log, metrics_md, plot_a, plot_b, plot_c, plot_d, download_zip, poisoned_gallery, ai_report_md, interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
            )

            run_full_torch_event = run_full_torch_btn.click(
                fn=ui_run_full_torch,
                inputs=[
                    train_mode, max_train_samples, epochs, batch_size,
                    attack_train_init, defense_train_init,
                    preprocess_choice,
                    torch_attack_name, torch_feature_layer,
                    gm_target_split, gm_target_index,
                    target_label, source_label, poison_fraction,
                    trigger_image, trigger_mask, trigger_location, trigger_alpha, trigger_scale,
                    fc_learning_rate, fc_decay_coeff, fc_stopping_tol, fc_obj_threshold,
                    fc_num_old_obj, fc_max_iter, fc_similarity_coeff, fc_watermark,
                    torch_gm_percent_poison, torch_gm_epsilon, torch_gm_max_trials, torch_gm_max_epochs, torch_gm_batch_size,
                    torch_sa_percent_poison, torch_sa_trigger_count, torch_sa_epsilon, torch_sa_max_trials, torch_sa_max_epochs, torch_sa_batch_size,
                    do_spectral, do_activation,
                    activation_nb_clusters, activation_nb_dims,
                    activation_reduce, activation_cluster_analysis, activation_ex_re_threshold,
                    do_neural_cleanse, nc_input_layer, nc_output_layer,
                    spectral_eps_multiplier, spectral_reject_rate_target, activation_reject_rate_target,
                ],
                outputs=[workflow_stage, param_summary, run_log, metrics_md, plot_a, plot_b, plot_c, plot_d, download_zip, poisoned_gallery, ai_report_md, interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
            )

            run_full_svm_event = run_full_svm_btn.click(
                fn=ui_run_full_svm,
                inputs=[
                    train_mode,
                    max_train_samples,
                    svm_model_mode,
                    svm_model_file,
                    svm_kernel,
                    svm_c,
                    svm_degree,
                    svm_gamma,
                    svm_coef0,
                    svm_tol,
                    svm_max_iter,
                    svm_poison_step,
                    svm_poison_eps,
                    svm_poison_max_iter,
                    svm_poison_fraction,
                    svm_poison_count,
                    svm_source_class,
                    svm_target_class,
                ],
                outputs=[workflow_stage, param_summary, run_log, metrics_md, plot_a, plot_b, plot_c, plot_d, download_zip, poisoned_gallery, ai_report_md, interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
            )

            ai_analyze_btn.click(
                fn=ui_ai_analyze,
                inputs=[],
                outputs=[ai_report_md, ai_analyze_btn],
            )

            interrupt_btn.click(
                fn=ui_request_interrupt,
                inputs=[],
                outputs=[interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
                queue=False,
            )
            interrupt_confirm_btn.click(
                fn=ui_confirm_interrupt_request,
                inputs=[],
                outputs=[workflow_stage, param_summary, run_log, metrics_md, plot_a, plot_b, plot_c, plot_d, download_zip, poisoned_gallery, ai_report_md, interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
                cancels=[run_full_tf_event, run_full_torch_event, run_full_svm_event],
                queue=False,
            )
            interrupt_cancel_btn.click(
                fn=ui_cancel_interrupt_request,
                inputs=[],
                outputs=[interrupt_btn, interrupt_notice, interrupt_confirm_btn, interrupt_cancel_btn],
                queue=False,
            )

            pipeline_visibility_outputs = [
                npz_tab,
                tabular_tab,
                keras_model_tab,
                torch_model_tab,
                svm_model_tab,
                training_tab,
                attack_tab,
                svm_attack_tab,
                defense_tab,
                report_tab,
                run_full_btn,
                run_full_torch_btn,
                run_full_svm_btn,
            ]
            pipeline_control_state_inputs = [attack_name, torch_attack_name, do_neural_cleanse, do_activation, do_spectral]
            pipeline_control_outputs = [
                epochs,
                batch_size,
                attack_train_init,
                defense_train_init,
                preprocess_choice,
                attack_name,
                clean_md,
                cl_eps,
                cl_eps_step,
                cl_max_iter,
                ht_learning_rate,
                ht_decay_coeff,
                ht_decay_iter,
                ht_max_iter,
                target_mode,
                select_all_targets_btn,
                source_label,
                cl_proxy_md,
                cl_use_robust_proxy,
                cl_proxy_epochs,
                cl_proxy_batch_size,
                cl_proxy_eps,
                cl_proxy_eps_step,
                cl_proxy_max_iter,
                cl_proxy_num_random_init,
                feature_layer,
                feature_hint,
                gm_md,
                gm_percent_poison,
                gm_epsilon,
                gm_max_trials,
                gm_max_epochs,
                gm_batch_size,
                torch_attack_name,
                torch_feature_layer,
                torch_feature_hint,
                fc_md,
                fc_learning_rate,
                fc_decay_coeff,
                fc_stopping_tol,
                fc_obj_threshold,
                fc_num_old_obj,
                fc_max_iter,
                fc_similarity_coeff,
                fc_watermark,
                torch_gm_md,
                torch_gm_percent_poison,
                torch_gm_epsilon,
                torch_gm_max_trials,
                torch_gm_max_epochs,
                torch_gm_batch_size,
                torch_sa_md,
                torch_sa_percent_poison,
                torch_sa_trigger_count,
                torch_sa_epsilon,
                torch_sa_max_trials,
                torch_sa_max_epochs,
                torch_sa_batch_size,
                gm_target_split,
                gm_target_index,
                preview_gm_target_btn,
                gm_target_preview,
                gm_target_info,
                trigger_image,
                trigger_mask,
                trigger_location,
                trigger_alpha,
                trigger_scale,
                preview_trigger_btn,
                preview_image,
                preview_info,
                poison_fraction,
                do_neural_cleanse,
                nc_input_layer,
                nc_output_layer,
                nc_steps,
                nc_init_cost,
                nc_norm,
                nc_learning_rate,
                nc_attack_success_threshold,
                nc_patience,
                nc_early_stop,
                nc_early_stop_threshold,
                nc_early_stop_patience,
                nc_cost_multiplier,
                nc_mitigation_types,
                activation_nb_clusters,
                activation_nb_dims,
                activation_reduce,
                activation_cluster_analysis,
                activation_ex_re_threshold,
                spectral_eps_multiplier,
                spectral_reject_rate_target,
                activation_reject_rate_target,
            ]
            pipeline_ui_outputs = [*pipeline_visibility_outputs, *pipeline_control_outputs]

            pipeline_selector.change(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )
            bootstrap_event = demo.load(
                fn=lambda: DEFAULT_PIPELINE_CHOICE,
                inputs=[],
                outputs=[pipeline_selector],
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=lambda: "torch",
                inputs=[],
                outputs=[pipeline_selector],
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=lambda: "svm",
                inputs=[],
                outputs=[pipeline_selector],
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )
            bootstrap_event = bootstrap_event.then(
                fn=lambda: DEFAULT_PIPELINE_CHOICE,
                inputs=[],
                outputs=[pipeline_selector],
                queue=False,
            )
            bootstrap_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )

            svm_model_mode.change(
                fn=ui_update_svm_mode_controls,
                inputs=[svm_model_mode],
                outputs=[svm_kernel, svm_c, svm_degree, svm_gamma, svm_coef0, svm_tol, svm_max_iter, svm_status, run_full_svm_btn],
            )
            svm_model_file.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_kernel.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_c.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_degree.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_gamma.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_coef0.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_tol.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )
            svm_max_iter.change(
                fn=ui_mark_svm_validation_stale,
                inputs=[svm_model_mode],
                outputs=[svm_status, run_full_svm_btn],
            )

            load_tabular_event = load_tabular_btn.click(
                fn=lambda tabular_file, tabular_label_column, tabular_val_ratio, tabular_test_ratio: ui_load_tabular(tabular_file, tabular_label_column, tabular_val_ratio, tabular_test_ratio, _generate_run_seed()),
                inputs=[tabular_file, tabular_label_column, tabular_val_ratio, tabular_test_ratio],
                outputs=[tabular_status, tabular_preview_table, run_full_svm_btn],
            )
            load_tabular_event = load_tabular_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )
            refresh_tabular_preview_btn.click(
                fn=ui_refresh_tabular_preview,
                inputs=[tabular_preview_split, tabular_preview_rows],
                outputs=[tabular_preview_table],
            )

            validate_h5_event = validate_h5.click(
                fn=ui_load_h5,
                inputs=[h5_file, use_logits],
                outputs=[
                    h5_status,
                    feature_layer,
                    feature_hint,
                    attack_name,
                    clean_md,
                    cl_eps,
                    cl_eps_step,
                    cl_max_iter,
                    ht_learning_rate,
                    ht_decay_coeff,
                    ht_decay_iter,
                    ht_max_iter,
                    target_mode,
                    select_all_targets_btn,
                    source_label,
                    cl_proxy_md,
                    cl_use_robust_proxy,
                    cl_proxy_epochs,
                    cl_proxy_batch_size,
                    cl_proxy_eps,
                    cl_proxy_eps_step,
                    cl_proxy_max_iter,
                    cl_proxy_num_random_init,
                    gm_md,
                    gm_percent_poison,
                    gm_epsilon,
                    gm_max_trials,
                    gm_max_epochs,
                    gm_batch_size,
                    run_full_btn,
                ],
            )
            validate_h5_event = validate_h5_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )

            validate_torch_model_event = validate_torch_model_btn.click(
                fn=ui_validate_torch_model,
                inputs=[torch_model_file, torch_device],
                outputs=[
                    torch_status,
                    torch_feature_layer,
                    torch_feature_hint,
                    torch_attack_name,
                    fc_md,
                    fc_learning_rate,
                    fc_decay_coeff,
                    fc_stopping_tol,
                    fc_obj_threshold,
                    fc_num_old_obj,
                    fc_max_iter,
                    fc_similarity_coeff,
                    fc_watermark,
                    torch_gm_md,
                    torch_gm_percent_poison,
                    torch_gm_epsilon,
                    torch_gm_max_trials,
                    torch_gm_max_epochs,
                    torch_gm_batch_size,
                    torch_sa_md,
                    torch_sa_percent_poison,
                    torch_sa_trigger_count,
                    torch_sa_epsilon,
                    torch_sa_max_trials,
                    torch_sa_max_epochs,
                    torch_sa_batch_size,
                    source_label,
                    run_full_torch_btn,
                    gm_target_split,
                    gm_target_index,
                    preview_gm_target_btn,
                    gm_target_preview,
                    gm_target_info,
                    trigger_image,
                    trigger_mask,
                    trigger_location,
                    trigger_alpha,
                    trigger_scale,
                    preview_trigger_btn,
                    preview_image,
                    preview_info,
                    poison_fraction,
                ],
            )
            validate_torch_model_event = validate_torch_model_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )

            validate_svm_model_event = validate_svm_model_btn.click(
                fn=ui_validate_svm_model,
                inputs=[
                    svm_model_mode,
                    svm_model_file,
                    svm_kernel,
                    svm_c,
                    svm_degree,
                    svm_gamma,
                    svm_coef0,
                    svm_tol,
                    svm_max_iter,
                ],
                outputs=[svm_status, run_full_svm_btn],
            )
            validate_svm_model_event = validate_svm_model_event.then(
                fn=ui_refresh_pipeline_ui,
                inputs=[pipeline_selector, *pipeline_control_state_inputs],
                outputs=pipeline_ui_outputs,
                queue=False,
            )

            preview_trigger_btn.click(
                fn=ui_preview_trigger,
                inputs=[trigger_image, trigger_mask, trigger_location, trigger_alpha, trigger_scale],
                outputs=[preview_image, preview_info],
            )
            preview_gm_target_btn.click(
                fn=ui_preview_gm_target,
                inputs=[gm_target_split, gm_target_index, preprocess_choice],
                outputs=[gm_target_preview, gm_target_info],
            )

            validate_h5.click(
                fn=ui_update_tf_trigger_visibility,
                inputs=[attack_name],
                outputs=[
                    trigger_image,
                    trigger_mask,
                    trigger_location,
                    trigger_alpha,
                    trigger_scale,
                    preview_trigger_btn,
                    preview_image,
                    preview_info,
                ],
            )
    demo.queue(default_concurrency_limit=2)
    demo.launch(app_kwargs={"middleware": [Middleware(StripFileRouteContentLengthMiddleware)]})


if __name__ == "__main__":
    main()