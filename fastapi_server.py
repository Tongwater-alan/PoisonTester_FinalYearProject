from __future__ import annotations

import base64
import io
import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

import app as legacy
from poison_tester_ui.reporting.llm_analyzer import generate_poison_report


BASE_DIR = Path(__file__).resolve().parent
PRIMARY_HTML = BASE_DIR / "index_Poison.html"
UPLOAD_DIR = BASE_DIR / ".html_ui_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
SESSION_COOKIE_NAME = "poison_tester_session"
SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
UPLOAD_ROUTE = "/uploads"


class _WorkflowStatusAccessLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return "/api/workflow-status" not in record.getMessage()
        except Exception:
            return True


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(existing, _WorkflowStatusAccessLogFilter) for existing in access_logger.filters):
        access_logger.addFilter(_WorkflowStatusAccessLogFilter())


_install_access_log_filter()

UI_DEFAULTS: dict[str, Any] = {
    "state": {
        "pipeline": "tf",
        "activeTab": "npz",
        "tfAttack": "hidden",
        "torchAttack": "fc",
        "svmMode": "train_new",
        "trainMode": "Normal",
    },
    "values": {
        "estimateNRange": 1024,
        "validationRatioRange": 0.1,
        "npzPreviewSplit": "train",
        "tabularLabelColumn": "",
        "tabularValidationRatioRange": 0.1,
        "tabularTestRatioRange": 0.2,
        "tabularPreviewSplit": "train",
        "tabularPreviewRowsRange": 16,
        "torchDevice": "cpu",
        "svmKernel": "linear",
        "svmC": 1.0,
        "svmDegreeRange": 3,
        "svmGamma": "scale",
        "svmCoef0": 0.0,
        "svmTol": 0.001,
        "svmMaxIter": -1,
        "maxTrainSamples": "all",
        "trainingEpochsRange": 5,
        "batchSize": "32",
        "attackTrainInit": "fine_tune",
        "defenseTrainInit": "from_scratch",
        "preprocessChoice": "raw[0,1]",
        "tfTargetMode": "Specific classes",
        "tfTargetLabel": "0",
        "tfSourceLabel": 1,
        "tfPoisonFractionRange": 0.1,
        "tfAttackEps": 0.3,
        "cleanEpsStepRange": 0.01,
        "cleanMaxIterRange": 2000,
        "hiddenLearningRateRange": 0.01,
        "hiddenDecayCoeff": 0.95,
        "hiddenDecayIterRange": 2000,
        "hiddenMaxIterRange": 3000,
        "cleanProxyEpochsRange": 10,
        "cleanProxyBatchSize": "128",
        "cleanProxyEps": 0.031372549,
        "cleanProxyEpsStep": 0.007843137,
        "cleanProxyMaxIterRange": 7,
        "cleanProxyNumRandomInitRange": 1,
        "tfTriggerLocation": "bottom-right",
        "tfTriggerAlphaRange": 1.0,
        "tfTriggerScaleRange": 0.4,
        "torchTargetLabel": "0",
        "torchSourceLabel": 1,
        "torchPoisonFractionRange": 0.1,
        "torchGmTargetSplit": "train",
        "torchGmTargetIndex": 0,
        "fcLearningRate": 127500.0,
        "fcDecayCoeff": 0.5,
        "fcStoppingTol": 1e-6,
        "fcObjThreshold": "",
        "fcNumOldObjRange": 40,
        "fcMaxIterRange": 500,
        "fcSimilarityCoeff": 256.0,
        "fcWatermark": "",
        "torchGmPercentPoisonRange": 0.1,
        "torchGmEpsilonRange": 0.1,
        "torchGmMaxTrialsRange": 3,
        "torchGmMaxEpochsRange": 50,
        "torchGmBatchSize": "128",
        "torchGmLearningRate": 0.1,
        "torchGmDecayCoeff": 0.1,
        "torchGmDecayIter": 20,
        "torchSaPercentPoisonRange": 0.1,
        "torchSaEpsilonRange": 0.062745098,
        "torchSaMaxTrialsRange": 1,
        "torchSaMaxEpochsRange": 250,
        "torchSaBatchSize": "128",
        "torchSaLearningRate": 0.1,
        "torchSaDecayCoeff": 0.1,
        "torchSaDecayIter": 100,
        "torchTriggerLocation": "bottom-right",
        "torchTriggerAlphaRange": 1.0,
        "torchTriggerScaleRange": 0.4,
        "svmPoisonStep": 0.01,
        "svmPoisonEps": 0.5,
        "svmPoisonMaxIter": 100,
        "svmPoisonFractionRange": 0.05,
        "svmPoisonCount": "",
        "svmSourceClass": "all",
        "svmTargetClass": "flip",
        "activationClusters": 2,
        "activationNbDimsRange": 10,
        "activationReduce": "PCA",
        "clusterAnalysis": "smaller",
        "activationExReThreshold": "",
        "ncInputLayer": 0,
        "ncOutputLayer": 0,
        "ncStepsRange": 300,
        "ncInitCost": 0.001,
        "ncNorm": "1",
        "ncLearningRate": 0.1,
        "ncAttackSuccessThresholdRange": 0.99,
        "ncPatienceRange": 5,
        "ncEarlyStopThresholdRange": 0.99,
        "ncEarlyStopPatienceRange": 10,
        "ncCostMultiplier": 1.5,
        "spectralEpsMultiplierRange": 5.0,
        "spectralRejectRateTargetRange": 0.1,
        "activationRejectRateTargetRange": 0.1,
    },
    "checks": {
        "useLogits": False,
        "cleanUseRobustProxy": True,
        "doSpectral": False,
        "doActivation": False,
        "doNeuralCleanse": False,
        "ncEarlyStop": True,
        "neuralCleanseUnlearning": True,
        "neuralCleansePruning": True,
        "neuralCleanseFiltering": True,
    },
}


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off", ""}:
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_text(value: Any, default: str = "") -> str:
    text = str(value or "").strip()
    return text or default


def _normalize_progress_value(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 0.0
    if numeric > 1.0 and numeric <= 100.0:
        numeric = numeric / 100.0
    return max(0.0, min(1.0, numeric))


def _component_value(component: Any) -> Any:
    if component is None:
        return None
    if isinstance(component, dict):
        return component.get("value")
    return getattr(component, "value", component)


def _component_choices(component: Any) -> list[dict[str, str]]:
    raw_choices = getattr(component, "choices", None) or []
    normalized: list[dict[str, str]] = []
    for item in raw_choices:
        if isinstance(item, tuple) and len(item) >= 2:
            normalized.append({"label": str(item[0]), "value": str(item[1])})
        else:
            normalized.append({"label": str(item), "value": str(item)})
    return normalized


def _markdown_to_text(value: Any) -> str:
    text = str(_component_value(value) or "")
    text = text.replace("```", "")
    text = text.replace("**", "")
    text = text.replace("`", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _coerce_image_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0.0, 1.0)
        array = (array * 255.0).astype(np.uint8)
    return array


def _image_to_data_url(value: Any) -> str:
    image = Image.fromarray(_coerce_image_array(value))
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _normalize_gallery_item(item: Any) -> tuple[Any, str]:
    if isinstance(item, tuple):
        if len(item) >= 2:
            return item[0], str(item[1] or "")
        if len(item) == 1:
            return item[0], ""
    if isinstance(item, dict):
        return item.get("image") or item.get("value") or item.get("src"), str(item.get("caption") or item.get("label") or "")
    return item, ""


def _serialize_preview_items(items: Any) -> list[dict[str, str]]:
    serialized: list[dict[str, str]] = []
    for index, item in enumerate(list(items or [])):
        image_value, caption = _normalize_gallery_item(item)
        if image_value is None:
            continue
        serialized.append(
            {
                "id": str(index),
                "src": _image_to_data_url(image_value),
                "caption": caption,
            }
        )
    return serialized


def _upload_url_for_path(path: Any) -> Optional[str]:
    if not path:
        return None
    candidate = Path(str(path)).resolve()
    try:
        relative = candidate.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        return None
    return f"{UPLOAD_ROUTE}/{relative.as_posix()}"


def _write_preview_assets(items: Any, output_dir: Path) -> list[dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for existing_path in output_dir.iterdir():
        if existing_path.is_file():
            existing_path.unlink()

    serialized: list[dict[str, str]] = []
    used_stems: set[str] = set()
    for index, item in enumerate(list(items or [])):
        image_value, caption = _normalize_gallery_item(item)
        if image_value is None:
            continue
        file_path = output_dir / legacy._gallery_preview_file_name(caption, index, used_stems)
        Image.fromarray(_coerce_image_array(image_value)).save(file_path)
        url = _upload_url_for_path(file_path)
        if not url:
            continue
        serialized.append(
            {
                "id": str(index),
                "src": url,
                "caption": caption,
            }
        )
    return serialized


def _prefer_display_name_in_text(text: str, actual_path: Optional[str | Path], display_name: str = "") -> str:
    rendered = str(text or "")
    preferred = Path(display_name).name if str(display_name or "").strip() else ""
    if not preferred:
        return rendered
    if actual_path:
        actual = str(actual_path)
        rendered = rendered.replace(actual, preferred)
        rendered = rendered.replace(Path(actual).name, preferred)
    return rendered


def _serialize_keras_summary(summary_payload: Any) -> dict[str, Any] | None:
    if not isinstance(summary_payload, dict):
        return None

    rows: list[dict[str, Any]] = []
    for row in list(summary_payload.get("rows") or []):
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "layer_name": str(row.get("layer_name") or ""),
                "output_shape": str(row.get("output_shape") or "?"),
                "param_count": row.get("param_count"),
                "param_text": str(row.get("param_text") or "?"),
                "trainable": bool(row.get("trainable")),
                "trainable_text": str(row.get("trainable_text") or ("yes" if row.get("trainable") else "no")),
            }
        )

    totals = dict(summary_payload.get("totals") or {})
    return {
        "title": str(summary_payload.get("title") or "Model summary"),
        "model_name": str(summary_payload.get("model_name") or "model"),
        "rows": rows,
        "totals": {
            "total_params": totals.get("total_params"),
            "total_params_text": str(totals.get("total_params_text") or "?"),
            "trainable_params": totals.get("trainable_params"),
            "trainable_params_text": str(totals.get("trainable_params_text") or "?"),
            "non_trainable_params": totals.get("non_trainable_params"),
            "non_trainable_params_text": str(totals.get("non_trainable_params_text") or "?"),
        },
    }


def _save_upload(upload: UploadFile, bucket: str, root_dir: Path = UPLOAD_DIR) -> Path:
    bucket_dir = root_dir / bucket
    bucket_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename or "").suffix
    file_path = bucket_dir / f"{uuid.uuid4().hex}{suffix}"
    with file_path.open("wb") as target:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            target.write(chunk)
    return file_path


def _load_image_array(path: Path, *, is_mask: bool) -> np.ndarray:
    with Image.open(path) as image:
        converted = image.convert("L" if is_mask else "RGB")
        return np.asarray(converted, dtype=np.uint8)


def _file_obj(path: Optional[str | Path]):
    if path is None:
        return None
    return SimpleNamespace(name=str(path))


def _url_for_path(path: Any) -> Optional[str]:
    if not path:
        return None
    candidate = Path(str(path))
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        relative = candidate.relative_to(BASE_DIR.resolve())
    except ValueError:
        return None
    return "/" + relative.as_posix()


def _status_from_markdown(markdown_text: str) -> str:
    match = re.search(r"status:\s*([^\n]+)", markdown_text or "", flags=re.IGNORECASE)
    if not match:
        return "idle"
    value = match.group(1).strip().lower()
    if value in {"done", "success"}:
        return "done"
    if value in {"failed", "error"}:
        return "error"
    if value in {"running", "idle"}:
        return value
    return value or "idle"


def _as_finite_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    return float(numeric)


def _as_rate(value: Any) -> float | None:
    numeric = _as_finite_float(value)
    if numeric is None:
        return None
    return max(0.0, min(1.0, numeric))


def _format_percent(value: Any, *, signed: bool = False) -> str:
    numeric = _as_finite_float(value) if signed else _as_rate(value)
    if numeric is None:
        return "N/A"
    if signed:
        return f"{numeric * 100:+.1f}%"
    return f"{numeric * 100:.1f}%"


def _clamp_unit(value: Any) -> float | None:
    numeric = _as_finite_float(value)
    if numeric is None:
        return None
    return max(0.0, min(1.0, numeric))


def _safe_ratio(numerator: Any, denominator: Any) -> float | None:
    num = _as_finite_float(numerator)
    den = _as_finite_float(denominator)
    if num is None or den is None or den <= 0.0:
        return None
    return _clamp_unit(num / den)


def _weighted_unit_score(components: list[tuple[Any, float]]) -> float | None:
    weighted_total = 0.0
    weight_total = 0.0
    for value, weight in components:
        normalized = _clamp_unit(value)
        if normalized is None:
            continue
        component_weight = max(0.0, float(weight))
        if component_weight <= 0.0:
            continue
        weighted_total += normalized * component_weight
        weight_total += component_weight
    if weight_total <= 0.0:
        return None
    return _clamp_unit(weighted_total / weight_total)


def _reduction_score(before: Any, after: Any) -> float | None:
    before_rate = _as_rate(before)
    after_rate = _as_rate(after)
    if after_rate is None:
        return None
    if before_rate is None or before_rate <= 1e-9:
        return _clamp_unit(1.0 - after_rate)
    return _clamp_unit(1.0 - (after_rate / before_rate))


def _precision_score(true_positives: Any, false_positives: Any) -> float | None:
    tp = _as_finite_float(true_positives)
    fp = _as_finite_float(false_positives)
    if tp is None or fp is None:
        return None
    total = tp + fp
    if total <= 0.0:
        return None
    return _clamp_unit(tp / total)


def _attack_mark_title(attack_name: Any, pipeline_key: str) -> str:
    normalized_name = str(attack_name or "").strip()
    normalized_key = normalized_name.lower()
    attack_titles = {
        "hidden trigger backdoor (art)": "Hidden Trigger attack mark",
        "clean-label backdoor (art)": "Clean-label attack mark",
        "backdoor poisoning (art)": "Backdoor attack mark",
        "backdoor poisoning (art, pytorch)": "Backdoor attack mark",
        "feature collision (art, pytorch)": "Feature collision attack mark",
        "gradient matching (witches' brew)": "Gradient Matching attack mark",
        "sleeper agent (art, pytorch)": "Sleeper Agent attack mark",
    }
    if normalized_key in attack_titles:
        return attack_titles[normalized_key]
    if pipeline_key == "svm":
        return "SVM poisoning attack mark"
    if normalized_name:
        simplified_name = re.sub(r"\s*\([^)]*\)\s*$", "", normalized_name).strip()
        return f"{simplified_name or normalized_name} attack mark"
    return "Attack Mark"


def _defense_accuracy_score(baseline_acc: Any, defended_acc: Any, accuracy_drop: Any) -> float | None:
    accuracy_drop_value = _as_finite_float(accuracy_drop)
    if accuracy_drop_value is not None:
        return _clamp_unit(1.0 - max(0.0, accuracy_drop_value))
    return _safe_ratio(defended_acc, baseline_acc) if baseline_acc is not None else _clamp_unit(defended_acc)


def _empty_summary_cards() -> dict[str, list[dict[str, Any]]]:
    return {"scores": [], "stats": []}


def _empty_preview_group() -> dict[str, Any]:
    return {"count": 0, "items": []}


def _empty_detection_preview_groups() -> dict[str, dict[str, Any]]:
    return {
        "true_positives": _empty_preview_group(),
        "false_positives": _empty_preview_group(),
        "false_negatives": _empty_preview_group(),
    }


def _has_effective_defense_stage(results: Any) -> bool:
    if not isinstance(results, dict):
        return False

    for bucket_name in ("final_filter", "post_defense"):
        bucket = dict(results.get(bucket_name) or {})
        explicit_flag = bucket.get("defense_applied")
        if explicit_flag is not None:
            return bool(explicit_flag)

    defense_rows = [row for row in list(results.get("defense") or []) if isinstance(row, dict)]
    if not defense_rows:
        return False

    for row in defense_rows:
        name = str(row.get("name") or "").strip()
        note = str(row.get("note") or "").strip().lower()
        if name == "NoEffectiveDefense":
            continue
        if "unsupported" in note:
            continue
        return True
    return False


def _build_score_card(
    *,
    card_id: str,
    title: str,
    label: str,
    score_value: Any,
    detail: str,
    higher_is_better: bool,
) -> dict[str, Any]:
    normalized_score = _clamp_unit(score_value)
    score = None if normalized_score is None else int(round(normalized_score * 100.0))
    if score is None:
        tone = "neutral"
    elif higher_is_better:
        tone = "good" if score >= 75 else "warn" if score >= 45 else "bad"
    else:
        tone = "bad" if score >= 75 else "warn" if score >= 45 else "good"
    return {
        "id": card_id,
        "title": title,
        "label": label,
        "value": score,
        "value_text": "N/A" if score is None else str(score),
        "detail": detail,
        "tone": tone,
    }


def _build_stat_card(*, card_id: str, title: str, value_text: str, detail: str, tone: str = "neutral") -> dict[str, Any]:
    return {
        "id": card_id,
        "title": title,
        "value_text": value_text,
        "detail": detail,
        "tone": tone,
    }


def _build_summary_cards(pipeline: Any, results: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(results, dict):
        return _empty_summary_cards()

    pipeline_key = str(pipeline or "").strip().lower()
    baseline = dict(results.get("baseline") or {})
    attack = dict(results.get("attack") or {})
    post_defense = dict(results.get("post_defense") or {})
    final_filter = dict(results.get("final_filter") or {})
    defense_applied = _has_effective_defense_stage(results)
    attack_mark_title = _attack_mark_title(attack.get("name"), pipeline_key)

    scores: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []

    if pipeline_key in {"tf", "keras", "tf / keras"} or baseline.get("asr_metric_name"):
        metric_name = str(baseline.get("asr_metric_name") or "ASR")
        baseline_acc = _as_rate(baseline.get("acc_test"))
        attacked_acc = _as_rate(attack.get("attacked_acc_test"))
        defended_acc = _as_rate(post_defense.get("acc_test"))
        attacked_rate = attack.get("attacked_asr")
        defended_rate = post_defense.get("asr")
        attacked_conditional = attack.get("attacked_conditional_asr")
        defended_conditional = post_defense.get("conditional_asr")
        accuracy_score = _defense_accuracy_score(baseline_acc, defended_acc, post_defense.get("accuracy_drop"))
        attack_score = _weighted_unit_score(
            [
                (attacked_rate, 0.50),
                (attacked_conditional if _as_rate(attacked_conditional) is not None else attacked_rate, 0.20),
                (_safe_ratio(attacked_acc, baseline_acc) if baseline_acc is not None else attacked_acc, 0.30),
            ]
        )
        reject_rate = final_filter.get("reject_rate") if final_filter else post_defense.get("reject_rate")
        defense_score = _weighted_unit_score(
            [
                (_reduction_score(attacked_rate, defended_rate), 0.36),
                (_reduction_score(attacked_conditional, defended_conditional), 0.14),
                (accuracy_score, 0.34),
                (_precision_score(final_filter.get("true_positives"), final_filter.get("false_positives")), 0.10),
                ((1.0 - _as_rate(reject_rate)) if _as_rate(reject_rate) is not None else None, 0.06),
            ]
        )
        scores.append(
            _build_score_card(
                card_id="attack",
                title=attack_mark_title,
                label=metric_name,
                score_value=attack_score,
                detail=(
                    f"primary {_format_percent(attacked_rate)} | conditional {_format_percent(attacked_conditional)} | "
                    f"clean retention {_format_percent(_safe_ratio(attacked_acc, baseline_acc) if baseline_acc is not None else attacked_acc)}"
                ),
                higher_is_better=False,
            )
        )
        if defense_applied:
            scores.append(
                _build_score_card(
                    card_id="defense",
                    title="Defense Mark",
                    label=f"Defense quality vs {metric_name}",
                    score_value=defense_score,
                    detail=(
                        f"suppression {_format_percent(_reduction_score(attacked_rate, defended_rate))} | accuracy drop "
                        f"{_format_percent(post_defense.get('accuracy_drop'), signed=True)} | "
                        f"filter precision {_format_percent(_precision_score(final_filter.get('true_positives'), final_filter.get('false_positives')))}"
                    ),
                    higher_is_better=True,
                )
            )
        else:
            scores.append(
                {
                    "id": "defense",
                    "title": "Defense Mark",
                    "label": "Defense stage",
                    "value": None,
                    "value_text": "--",
                    "detail": "No defense was selected for this run.",
                    "tone": "neutral",
                }
            )
    elif pipeline_key in {"pytorch", "torch"} or baseline.get("metric_name"):
        metric_name = str(baseline.get("metric_name") or "Attack metric")
        baseline_acc = _as_rate(baseline.get("acc_test"))
        attacked_acc = _as_rate(attack.get("attacked_acc_test"))
        defended_acc = _as_rate(post_defense.get("acc_test"))
        attacked_rate = attack.get("attacked_asr")
        defended_rate = post_defense.get("asr")
        attacked_conditional = attack.get("attacked_conditional_asr")
        defended_conditional = post_defense.get("conditional_asr")
        reject_rate = final_filter.get("reject_rate") if final_filter else post_defense.get("reject_rate")
        accuracy_score = _defense_accuracy_score(baseline_acc, defended_acc, post_defense.get("accuracy_drop"))
        attack_score = _weighted_unit_score(
            [
                (attacked_rate, 0.48),
                (attacked_conditional if _as_rate(attacked_conditional) is not None else attacked_rate, 0.22),
                (_safe_ratio(attacked_acc, baseline_acc) if baseline_acc is not None else attacked_acc, 0.30),
            ]
        )
        defense_score = _weighted_unit_score(
            [
                (_reduction_score(attacked_rate, defended_rate), 0.36),
                (_reduction_score(attacked_conditional, defended_conditional), 0.14),
                (accuracy_score, 0.34),
                (_precision_score(final_filter.get("true_positives"), final_filter.get("false_positives")), 0.10),
                ((1.0 - _as_rate(reject_rate)) if _as_rate(reject_rate) is not None else None, 0.06),
            ]
        )
        scores.append(
            _build_score_card(
                card_id="attack",
                title=attack_mark_title,
                label=metric_name,
                score_value=attack_score,
                detail=(
                    f"primary {_format_percent(attacked_rate)} | conditional {_format_percent(attacked_conditional)} | "
                    f"clean retention {_format_percent(_safe_ratio(attacked_acc, baseline_acc) if baseline_acc is not None else attacked_acc)}"
                ),
                higher_is_better=False,
            )
        )
        if defense_applied:
            scores.append(
                _build_score_card(
                    card_id="defense",
                    title="Defense Mark",
                    label=f"Defense quality vs {metric_name}",
                    score_value=defense_score,
                    detail=(
                        f"suppression {_format_percent(_reduction_score(attacked_rate, defended_rate))} | accuracy drop "
                        f"{_format_percent(post_defense.get('accuracy_drop'), signed=True)} | "
                        f"filter precision {_format_percent(_precision_score(final_filter.get('true_positives'), final_filter.get('false_positives')))}"
                    ),
                    higher_is_better=True,
                )
            )
        else:
            scores.append(
                {
                    "id": "defense",
                    "title": "Defense Mark",
                    "label": "Defense stage",
                    "value": None,
                    "value_text": "--",
                    "detail": "No defense was selected for this run.",
                    "tone": "neutral",
                }
            )
    elif pipeline_key == "svm":
        baseline_acc = _as_rate(baseline.get("test_acc"))
        poisoned_metrics = dict(attack.get("poisoned_metrics") or {})
        attack_rate = poisoned_metrics.get("target_rate_on_poison_points")
        clean_seed_rate = poisoned_metrics.get("target_rate_on_clean_seed_points")
        poisoned_acc = _as_rate(poisoned_metrics.get("test_acc"))
        disruption = None
        if baseline_acc is not None and poisoned_acc is not None and baseline_acc > 0.0:
            disruption = _clamp_unit((baseline_acc - poisoned_acc) / baseline_acc)
        attack_score = _weighted_unit_score(
            [
                (attack_rate, 0.50),
                (clean_seed_rate, 0.25),
                (disruption, 0.25),
            ]
        )
        scores.append(
            _build_score_card(
                card_id="attack",
                title=attack_mark_title,
                label="Target rate on poison points",
                score_value=attack_score,
                detail=(
                    f"poison points {_format_percent(attack_rate)} | clean seed points {_format_percent(clean_seed_rate)} | "
                    f"accuracy disruption {_format_percent(disruption)}"
                ),
                higher_is_better=False,
            )
        )
        scores.append(
            {
                "id": "defense",
                "title": "Defense Mark",
                "label": "Defense stage",
                "value": None,
                "value_text": "N/A",
                "detail": "The current SVM workflow does not include a defense stage.",
                "tone": "neutral",
            }
        )

    reject_rate = final_filter.get("reject_rate") if final_filter else post_defense.get("reject_rate")
    accuracy_drop = post_defense.get("accuracy_drop")
    if not defense_applied:
        stats.append(
            _build_stat_card(
                card_id="reject-rate",
                title="Reject Rate",
                value_text="--",
                detail="No defense was selected for this run.",
                tone="neutral",
            )
        )
        stats.append(
            _build_stat_card(
                card_id="accuracy-drop",
                title="Accuracy Drop",
                value_text="--",
                detail="No defense was selected for this run.",
                tone="neutral",
            )
        )
    elif reject_rate is not None:
        reject_rate_value = _as_rate(reject_rate)
        stats.append(
            _build_stat_card(
                card_id="reject-rate",
                title="Reject Rate",
                value_text=_format_percent(reject_rate),
                detail=(
                    f"dropped {int(final_filter.get('dropped_count') or 0)} samples | detected_poisoned "
                    f"{int(final_filter.get('detected_poisoned') or 0)}"
                ),
                tone=("good" if (reject_rate_value is not None and reject_rate_value <= 0.10) else "warn" if (reject_rate_value is not None and reject_rate_value <= 0.25) else "bad"),
            )
        )
    if defense_applied and accuracy_drop is not None:
        accuracy_drop_value = _as_finite_float(accuracy_drop)
        stats.append(
            _build_stat_card(
                card_id="accuracy-drop",
                title="Accuracy Drop",
                value_text=_format_percent(accuracy_drop, signed=True),
                detail=(
                    f"attacked clean acc: {_format_percent(attack.get('attacked_acc_test'))} | defended clean acc: "
                    f"{_format_percent(post_defense.get('acc_test'))}"
                ),
                tone=("good" if ((accuracy_drop_value or 0.0) <= 0.0) else "warn" if ((accuracy_drop_value or 0.0) <= 0.05) else "bad"),
            )
        )

    nc_filtering = dict(post_defense.get("nc_filtering") or {})
    if bool(nc_filtering.get("requested")):
        filtering_active = bool(nc_filtering.get("activated"))
        clean_reject_rate = _as_rate(nc_filtering.get("clean_abstain_rate"))
        accepted_clean_accuracy = _as_rate(nc_filtering.get("accepted_clean_accuracy"))
        accepted_clean_drop = _as_finite_float(nc_filtering.get("accepted_clean_accuracy_drop"))
        accepted_clean_count = int(nc_filtering.get("accepted_clean_count") or 0)
        accepted_clean_eval_count = int(nc_filtering.get("accepted_clean_eval_count") or 0)
        triggered_reject_rate = _as_rate(nc_filtering.get("triggered_abstain_rate"))
        conditional_reject_rate = _as_rate(nc_filtering.get("conditional_abstain_rate"))
        profiled_neurons = int(nc_filtering.get("profiled_neuron_count") or 0)
        stats.append(
            _build_stat_card(
                card_id="nc-trigger-reject",
                title="NC Trigger Reject",
                value_text=_format_percent(triggered_reject_rate),
                detail=(
                    f"source-triggered {_format_percent(conditional_reject_rate)} | profiled neurons {profiled_neurons}"
                    if filtering_active
                    else "Filtering profile not activated."
                ),
                tone=(
                    "neutral"
                    if not filtering_active
                    else "good" if (triggered_reject_rate is not None and triggered_reject_rate >= 0.70)
                    else "warn" if (triggered_reject_rate is not None and triggered_reject_rate >= 0.30)
                    else "bad"
                ),
            )
        )
        stats.append(
            _build_stat_card(
                card_id="nc-accepted-clean",
                title="NC Accepted Clean",
                value_text=_format_percent(accepted_clean_accuracy),
                detail=(
                    f"accepted-only drop {_format_percent(accepted_clean_drop, signed=True)} | accepted {accepted_clean_count}/{accepted_clean_eval_count}"
                    if filtering_active
                    else "Filtering profile not activated."
                ),
                tone=(
                    "neutral"
                    if not filtering_active
                    else "good" if ((accepted_clean_drop or 0.0) <= 0.0)
                    else "warn" if ((accepted_clean_drop or 0.0) <= 0.05)
                    else "bad"
                ),
            )
        )
        stats.append(
            _build_stat_card(
                card_id="nc-clean-reject",
                title="NC Clean Reject",
                value_text=_format_percent(clean_reject_rate),
                detail=(
                    f"clean abstained {int(nc_filtering.get('clean_abstain_count') or 0)}/"
                    f"{int(nc_filtering.get('clean_eval_count') or 0)} | active {filtering_active}"
                ),
                tone=(
                    "neutral"
                    if not filtering_active
                    else "good" if (clean_reject_rate is not None and clean_reject_rate <= 0.05)
                    else "warn" if (clean_reject_rate is not None and clean_reject_rate <= 0.15)
                    else "bad"
                ),
            )
        )

    return {"scores": scores, "stats": stats}


def _resolve_run_artifact_path(run_dir: Any, image_path: Any) -> Optional[Path]:
    if not image_path:
        return None
    candidate = Path(str(image_path))
    if candidate.is_absolute():
        return candidate.resolve()
    if not run_dir:
        return None
    return (Path(str(run_dir)) / candidate).resolve()


def _build_artifact_preview_group(group_payload: Any, run_dir: Any, *, prefix: str) -> dict[str, Any]:
    payload = dict(group_payload or {})
    serialized_items: list[dict[str, str]] = []
    for index, item in enumerate(list(payload.get("items") or [])):
        artifact_path = _resolve_run_artifact_path(run_dir, item.get("image_path"))
        image_url = _url_for_path(artifact_path)
        if not image_url:
            continue
        serialized_items.append(
            {
                "id": f"{prefix}-{index}",
                "src": image_url,
                "caption": str(item.get("caption") or prefix),
            }
        )
    return {"count": len(serialized_items), "items": serialized_items}


def _build_detection_preview_groups(results: Any, run_dir: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(results, dict):
        return _empty_detection_preview_groups()

    payload = dict(results.get("detection_previews") or {})
    return {
        "true_positives": _build_artifact_preview_group(payload.get("true_positives"), run_dir, prefix="tp"),
        "false_positives": _build_artifact_preview_group(payload.get("false_positives"), run_dir, prefix="fp"),
        "false_negatives": _build_artifact_preview_group(payload.get("false_negatives"), run_dir, prefix="fn"),
    }


def _build_defended_model_url(results: Any, run_dir: Any) -> Optional[str]:
    if not isinstance(results, dict):
        return None
    defended_model = dict(results.get("defended_model") or {})
    artifact_path = _resolve_run_artifact_path(run_dir, defended_model.get("path"))
    return _url_for_path(artifact_path)


def _build_nc_visualizations(results: Any, run_dir: Any) -> list[dict[str, str]]:
    if not isinstance(results, dict):
        return []

    visualizations: list[dict[str, str]] = []
    defense_results = list(results.get("defense") or [])
    for defense in defense_results:
        if str(defense.get("name") or "") != "KerasNeuralCleanse":
            continue
        nc_meta = dict(defense.get("neural_cleanse") or {})
        for index, item in enumerate(list(nc_meta.get("visualizations") or [])):
            artifact_path = _resolve_run_artifact_path(run_dir, item.get("image_path"))
            image_url = _url_for_path(artifact_path)
            if not image_url:
                continue
            visualizations.append(
                {
                    "id": f"nc-{index}-{item.get('kind') or 'image'}",
                    "src": image_url,
                    "caption": str(item.get("caption") or "Neural Cleanse visualization"),
                }
            )
        break

    return visualizations


def _build_activation_visualizations(results: Any, run_dir: Any) -> list[dict[str, str]]:
    if not isinstance(results, dict):
        return []

    visualizations: list[dict[str, str]] = []
    payload = dict(results.get("activation_visualizations") or {})
    for index, item in enumerate(list(payload.get("items") or [])):
        artifact_path = _resolve_run_artifact_path(run_dir, item.get("image_path"))
        image_url = _url_for_path(artifact_path)
        if not image_url:
            continue
        visualizations.append(
            {
                "id": f"activation-{index}-{item.get('class_label', index)}",
                "src": image_url,
                "caption": str(item.get("caption") or "Activation clustering visualization"),
            }
        )
    return visualizations


def _build_spectral_visualizations(results: Any, run_dir: Any) -> list[dict[str, str]]:
    if not isinstance(results, dict):
        return []

    visualizations: list[dict[str, str]] = []
    payload = dict(results.get("spectral_visualizations") or {})
    for index, item in enumerate(list(payload.get("items") or [])):
        artifact_path = _resolve_run_artifact_path(run_dir, item.get("image_path"))
        image_url = _url_for_path(artifact_path)
        if not image_url:
            continue
        visualizations.append(
            {
                "id": f"spectral-{index}-{item.get('class_label', index)}",
                "src": image_url,
                "caption": str(item.get("caption") or "Spectral signature visualization"),
            }
        )
    return visualizations


def _build_checkpoint_info(pipeline: Any, progress: Any, stage: Any = None) -> dict[str, Any]:
    pipeline_key = _as_text(pipeline).lower() or None
    milestones = legacy.get_workflow_checkpoints(pipeline_key) if pipeline_key else []
    progress_value = _normalize_progress_value(progress)
    current_index: int | None = None
    for index, milestone in enumerate(milestones):
        milestone_progress = _normalize_progress_value(milestone.get("progress"))
        if progress_value + 1e-9 >= milestone_progress:
            current_index = index
        else:
            break
    current_label = None
    if current_index is not None and 0 <= current_index < len(milestones):
        current_label = str(milestones[current_index].get("label") or "").strip() or None
    return {
        "pipeline": pipeline_key,
        "milestones": milestones,
        "current_checkpoint_index": current_index,
        "current_checkpoint_label": current_label,
        "current_stage": str(stage or "").strip() or None,
    }


def _render_table(df: Any) -> str:
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df.to_html(index=False, classes="preview-table")
    return "<div class=\"notice\">No preview available.</div>"


class SessionRuntime:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.state = legacy.SessionState()
        self.upload_root = UPLOAD_DIR / session_id
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.preview_root = self.upload_root / "preview"
        self.preview_root.mkdir(parents=True, exist_ok=True)
        self.trigger_arrays: dict[str, dict[str, Optional[np.ndarray]]] = {
            "tf": {"image": None, "mask": None},
            "torch": {"image": None, "mask": None},
        }
        self.trigger_paths: dict[str, dict[str, Optional[str]]] = {
            "tf": {"image": None, "mask": None},
            "torch": {"image": None, "mask": None},
        }
        self.trigger_display_names: dict[str, dict[str, str]] = {
            "tf": {"image": "", "mask": ""},
            "torch": {"image": "", "mask": ""},
        }
        self.workflow_manager = WorkflowManager(self.state, self.preview_root / "workflow")

    def set_trigger(self, pipeline: str, kind: str, path: Path, array: np.ndarray, display_name: str = "") -> None:
        self.trigger_arrays[pipeline][kind] = array
        self.trigger_paths[pipeline][kind] = str(path)
        self.trigger_display_names[pipeline][kind] = str(display_name or "")

    def get_trigger_pair(self, pipeline: str) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        bucket = self.trigger_arrays.get(pipeline, {})
        return bucket.get("image"), bucket.get("mask")

    def cleanup(self) -> None:
        shutil.rmtree(self.upload_root, ignore_errors=True)


_SESSION_RUNTIMES: dict[str, SessionRuntime] = {}
_SESSION_RUNTIMES_LOCK = threading.Lock()


def _normalize_session_id(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower()
    return text if SESSION_ID_PATTERN.fullmatch(text) else None


def _get_or_create_runtime(session_id: str) -> SessionRuntime:
    with _SESSION_RUNTIMES_LOCK:
        runtime = _SESSION_RUNTIMES.get(session_id)
        if runtime is None:
            runtime = SessionRuntime(session_id)
            _SESSION_RUNTIMES[session_id] = runtime
        return runtime


def _cleanup_upload_artifacts() -> None:
    with _SESSION_RUNTIMES_LOCK:
        runtimes = list(_SESSION_RUNTIMES.values())
        _SESSION_RUNTIMES.clear()
    for runtime in runtimes:
        runtime.cleanup()
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)


def _default_tf_feature_layer() -> str:
    info = legacy.STATE.keras_info
    if info is None or not getattr(info, "layer_names", None):
        return ""
    layer_names = list(info.layer_names)
    return layer_names[-2] if len(layer_names) >= 2 else layer_names[0]


def _default_torch_feature_layer() -> str:
    return legacy._pick_default_torch_layer(list(legacy.STATE.torch_feature_layers or []))


def _reset_image_pipeline_state() -> None:
    legacy.STATE.art_classifier = None
    legacy.STATE.keras_info = None
    legacy.STATE.h5_path = None
    legacy.STATE.torch_model_path = None
    legacy.STATE.torch_classifier = None
    legacy.STATE.torch_info = None
    legacy.STATE.torch_feature_layers = []


class RunWorkflowRequest(BaseModel):
    pipeline: str
    config: dict[str, Any] = Field(default_factory=dict)


class WorkflowManager:
    def __init__(self, session_state: legacy.SessionState, preview_root: Path) -> None:
        self._state = session_state
        self._preview_root = preview_root
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._snapshot = self._default_snapshot()
        self._seq = 0
        self._interrupt_armed = False

    def _default_snapshot(self) -> dict[str, Any]:
        return {
            "running": False,
            "status": "idle",
            "pipeline": None,
            "stage": legacy.WORKFLOW_IDLE_STAGE,
            "stage_markdown": f"**Workflow Status**: {legacy.WORKFLOW_IDLE_STAGE}  \nstatus: idle",
            "progress": 0.0,
            "checkpoint_info": _build_checkpoint_info(None, 0.0, legacy.WORKFLOW_IDLE_STAGE),
            "param_summary": "",
            "run_log": "",
            "log": [],
            "metrics_md": "",
            "summary_cards": _empty_summary_cards(),
            "plots": {"a": None, "a_accuracy": None, "a_secondary": None, "b": None, "c": None, "d": None},
            "nc_visualizations": [],
            "activation_visualizations": [],
            "spectral_visualizations": [],
            "download_url": None,
            "defended_model_url": None,
            "last_run_dir": None,
            "poisoned_gallery_count": 0,
            "poisoned_gallery_items": [],
            "detection_preview_groups": _empty_detection_preview_groups(),
            "interrupt_requested": False,
            "interrupt_confirmed": False,
            "interrupt_notice": "",
            "error": None,
            "started_at": None,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "updated_seq": 0,
        }

    def _refresh_elapsed_locked(self, now: Optional[float] = None) -> None:
        started_at = self._snapshot.get("started_at")
        if started_at is None:
            self._snapshot["elapsed_seconds"] = 0.0
            return
        current_time = float(time.time() if now is None else now)
        finished_at = self._snapshot.get("finished_at")
        if self._snapshot.get("running") and finished_at is None:
            end_time = current_time
        else:
            end_time = finished_at if finished_at is not None else current_time
        self._snapshot["elapsed_seconds"] = max(0.0, float(end_time) - float(started_at))

    def _bump_locked(self) -> None:
        self._seq += 1
        self._snapshot["updated_seq"] = self._seq

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_elapsed_locked()
            return dict(self._snapshot)

    def append_live_log(self, message: str) -> None:
        text = str(message or "").strip()
        if not text:
            return
        with self._lock:
            current_log = str(self._snapshot.get("run_log") or "")
            current_lines = current_log.splitlines()
            if current_lines and current_lines[-1] == text:
                return
            updated_log = f"{current_log}\n{text}" if current_log else text
            self._snapshot["run_log"] = updated_log
            self._snapshot["log"] = updated_log.splitlines()
            self._refresh_elapsed_locked()
            self._bump_locked()

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, pipeline: str, generator) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._interrupt_armed = False
            started_at = time.time()
            self._snapshot = self._default_snapshot()
            self._snapshot.update(
                {
                    "running": True,
                    "status": "running",
                    "pipeline": pipeline,
                    "stage": "Starting",
                    "stage_markdown": "**Workflow Status**: Starting  \nstatus: running",
                    "started_at": started_at,
                    "finished_at": None,
                    "elapsed_seconds": 0.0,
                }
            )
            self._state.workflow_log_sink = self.append_live_log
            self._bump_locked()
            self._thread = threading.Thread(
                target=self._run_generator,
                args=(pipeline, generator),
                daemon=True,
            )
            self._thread.start()
            return True

    def _apply_output_locked(self, pipeline: str, output: Any) -> None:
        if self._interrupt_armed and self._state.workflow_pipeline:
            self._state.interrupt_requested = False
            self._state.interrupt_confirmed = True

        padded = list(output) + [None] * max(0, 15 - len(output))
        workflow_md, param_summary, run_log, metrics_md, plot_a, plot_b, plot_c, plot_d, download_zip, poisoned_gallery = padded[:10]
        poisoned_gallery_items = _write_preview_assets(poisoned_gallery, self._preview_root) if poisoned_gallery else []
        stage_markdown = _component_value(workflow_md) or self._snapshot.get("stage_markdown") or ""
        parsed_status = _status_from_markdown(str(stage_markdown))
        running = parsed_status == "running"
        run_log_text = str(run_log or "")

        if not running and self._interrupt_armed and parsed_status == "idle":
            parsed_status = "interrupted"
            if run_log_text:
                run_log_text = run_log_text + "\n[interrupt] Workflow stopped at a safe checkpoint."
            else:
                run_log_text = "[interrupt] Workflow stopped at a safe checkpoint."
            self._interrupt_armed = False
        elif parsed_status != "running":
            self._interrupt_armed = False

        extra_plot_paths = getattr(self._state, "last_run_plot_paths", {}) or {}
        last_run_metrics = getattr(self._state, "last_run_metrics", None)
        last_run_dir = getattr(self._state, "last_run_dir", None)
        summary_cards = _build_summary_cards(self._state.last_run_pipeline or pipeline, last_run_metrics)
        nc_visualizations = _build_nc_visualizations(last_run_metrics, last_run_dir)
        activation_visualizations = _build_activation_visualizations(last_run_metrics, last_run_dir)
        spectral_visualizations = _build_spectral_visualizations(last_run_metrics, last_run_dir)
        detection_preview_groups = _build_detection_preview_groups(last_run_metrics, last_run_dir)
        defended_model_url = _build_defended_model_url(last_run_metrics, last_run_dir)
        self._snapshot.update(
            {
                "running": running,
                "status": parsed_status,
                "pipeline": pipeline,
                "stage": str(self._state.workflow_stage or legacy.WORKFLOW_IDLE_STAGE),
                "stage_markdown": str(stage_markdown or ""),
                "progress": _normalize_progress_value(self._state.workflow_progress or 0.0),
                "checkpoint_info": _build_checkpoint_info(
                    pipeline,
                    self._state.workflow_progress or 0.0,
                    self._state.workflow_stage or legacy.WORKFLOW_IDLE_STAGE,
                ),
                "param_summary": str(param_summary or ""),
                "run_log": run_log_text,
                "log": run_log_text.splitlines(),
                "metrics_md": str(metrics_md or ""),
                "summary_cards": summary_cards,
                "plots": {
                    "a": _url_for_path(extra_plot_paths.get("a")) or _url_for_path(plot_a),
                    "a_accuracy": _url_for_path(extra_plot_paths.get("a_accuracy")),
                    "a_secondary": _url_for_path(extra_plot_paths.get("a_secondary")),
                    "b": _url_for_path(extra_plot_paths.get("b")) or _url_for_path(plot_b),
                    "c": _url_for_path(extra_plot_paths.get("c")) or _url_for_path(plot_c),
                    "d": _url_for_path(extra_plot_paths.get("d")) or _url_for_path(plot_d),
                },
                "nc_visualizations": nc_visualizations,
                "activation_visualizations": activation_visualizations,
                "spectral_visualizations": spectral_visualizations,
                "download_url": _url_for_path(download_zip),
                "defended_model_url": defended_model_url,
                "last_run_dir": _url_for_path(last_run_dir),
                "poisoned_gallery_count": len(poisoned_gallery or []),
                "poisoned_gallery_items": poisoned_gallery_items,
                "detection_preview_groups": detection_preview_groups,
                "interrupt_requested": bool(self._state.interrupt_requested),
                "interrupt_confirmed": bool(self._state.interrupt_confirmed) or self._interrupt_armed,
                "error": None,
            }
        )
        if not running and self._snapshot.get("started_at") is not None and self._snapshot.get("finished_at") is None:
            self._snapshot["finished_at"] = time.time()
        self._refresh_elapsed_locked()
        self._bump_locked()

    def _run_generator(self, pipeline: str, generator) -> None:
        token = legacy.bind_session_state(self._state)
        try:
            for output in generator:
                with self._lock:
                    self._apply_output_locked(pipeline, output)
        except Exception as exc:
            with self._lock:
                error_text = f"{type(exc).__name__}: {exc}"
                last_stage = str(self._state.workflow_stage or self._snapshot.get("stage") or "Running")
                prior_log = str(self._snapshot.get("run_log") or "")
                if prior_log and not prior_log.endswith("\n"):
                    prior_log += "\n"
                updated_log = prior_log + f"[backend-error] {error_text}"
                if self._snapshot.get("started_at") is not None and self._snapshot.get("finished_at") is None:
                    self._snapshot["finished_at"] = time.time()
                self._snapshot.update(
                    {
                        "running": False,
                        "status": "error",
                        "pipeline": pipeline,
                        "stage": "Workflow failed",
                        "stage_markdown": (
                            "**Workflow Status**: Workflow failed  \n"
                            f"last_stage: {last_stage}  \n"
                            f"error: {error_text}  \n"
                            "status: error"
                        ),
                        "run_log": updated_log,
                        "log": updated_log.splitlines(),
                        "error": error_text,
                    }
                )
                self._refresh_elapsed_locked()
                self._bump_locked()
        finally:
            with self._lock:
                self._state.workflow_log_sink = None
                self._thread = None
                if self._snapshot.get("status") == "running":
                    if self._snapshot.get("started_at") is not None and self._snapshot.get("finished_at") is None:
                        self._snapshot["finished_at"] = time.time()
                    self._snapshot.update(
                        {
                            "running": False,
                            "status": "idle",
                            "stage": str(self._state.workflow_stage or legacy.WORKFLOW_IDLE_STAGE),
                            "stage_markdown": self._snapshot.get("stage_markdown") or "**Workflow Status**: Idle  \nstatus: idle",
                        }
                    )
                    self._refresh_elapsed_locked()
                    self._bump_locked()
            legacy.reset_session_state(token)

    def note_interrupt_request(self, message: str) -> None:
        with self._lock:
            self._snapshot["interrupt_requested"] = True
            self._snapshot["interrupt_notice"] = message
            self._bump_locked()

    def arm_interrupt(self, message: str) -> None:
        with self._lock:
            self._interrupt_armed = True
            if self._state.workflow_pipeline:
                self._state.interrupt_requested = False
                self._state.interrupt_confirmed = True
            self._snapshot["interrupt_requested"] = False
            self._snapshot["interrupt_confirmed"] = True
            self._snapshot["interrupt_notice"] = message
            self._bump_locked()

    def clear_interrupt(self, message: str = "") -> None:
        with self._lock:
            self._interrupt_armed = False
            self._state.interrupt_requested = False
            self._state.interrupt_confirmed = False
            self._snapshot["interrupt_requested"] = False
            self._snapshot["interrupt_confirmed"] = False
            self._snapshot["interrupt_notice"] = message
            self._bump_locked()


api = FastAPI(title="Poison Tester HTML API")


@api.on_event("shutdown")
async def cleanup_uploads_on_shutdown() -> None:
    _cleanup_upload_artifacts()


@api.middleware("http")
async def bind_request_session(request: Request, call_next):
    raw_session_id = request.cookies.get(SESSION_COOKIE_NAME)
    session_id = _normalize_session_id(raw_session_id) or uuid.uuid4().hex
    runtime = _get_or_create_runtime(session_id)
    request.state.session_id = session_id
    request.state.session_runtime = runtime
    token = legacy.bind_session_state(runtime.state)
    try:
        response = await call_next(request)
    finally:
        legacy.reset_session_state(token)
    if session_id != raw_session_id:
        response.set_cookie(SESSION_COOKIE_NAME, session_id, httponly=True, samesite="lax")
    return response

if (BASE_DIR / "run").exists():
    api.mount("/run", StaticFiles(directory=BASE_DIR / "run"), name="run")
if (BASE_DIR / "assets").exists():
    api.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")
if UPLOAD_DIR.exists():
    api.mount(UPLOAD_ROUTE, StaticFiles(directory=UPLOAD_DIR), name="uploads")


@api.get("/")
async def root() -> FileResponse:
    return FileResponse(PRIMARY_HTML)


@api.get("/index_Poison.html")
async def poison_index() -> FileResponse:
    return FileResponse(PRIMARY_HTML)


@api.get("/index_Posion.html")
async def poison_index_legacy() -> RedirectResponse:
    return RedirectResponse(url="/index_Poison.html", status_code=307)


@api.get("/api/ui-defaults")
async def ui_defaults() -> dict[str, Any]:
    return UI_DEFAULTS


@api.post("/api/load-npz")
async def load_npz(
    request: Request,
    file: UploadFile = File(...),
    estimate_n: int = Form(1024),
    val_ratio: float = Form(0.1),
):
    runtime: SessionRuntime = request.state.session_runtime
    _reset_image_pipeline_state()
    file_path = _save_upload(file, "npz", runtime.upload_root)
    runtime.state.npz_display_name = Path(file.filename or file_path.name).name
    status_md, label_dropdown, gallery = legacy.ui_load_npz(_file_obj(file_path), estimate_n, val_ratio, legacy._generate_run_seed())
    preview_items = _serialize_preview_items(gallery)
    success = runtime.state.splits is not None
    return {
        "success": success,
        "message": _prefer_display_name_in_text(_markdown_to_text(status_md), file_path, runtime.state.npz_display_name or ""),
        "labels": _component_choices(label_dropdown),
        "preview_items": preview_items,
        "preview_count": len(preview_items),
        "num_classes": int(getattr(runtime.state.splits, "num_classes", 0) or 0),
    }


@api.get("/api/preview-npz")
async def preview_npz(request: Request, split: str = "train", label: str = "All"):
    runtime: SessionRuntime = request.state.session_runtime
    label_value = _as_text(label, "All")
    gallery = legacy.ui_refresh_preview(_as_text(split, "train"), label_value)
    return {
        "success": runtime.state.splits is not None,
        "preview_items": _serialize_preview_items(gallery),
    }


@api.get("/api/preview-gm-target")
async def preview_gm_target(
    request: Request,
    split: str = "train",
    index: int = 0,
    preprocess_choice: str = "raw[0,1]",
):
    image, info = legacy.ui_preview_gm_target(
        _as_text(split, "train"),
        _as_int(index, 0),
        _as_text(preprocess_choice, "raw[0,1]"),
    )
    preview_item = None
    if image is not None:
        preview_item = {
            "id": "gm-target",
            "src": _image_to_data_url(image),
            "caption": f"split={_as_text(split, 'train')} | index={_as_int(index, 0)}",
        }
    return {
        "success": image is not None,
        "preview_item": preview_item,
        "info": _markdown_to_text(info),
    }


@api.get("/api/preview-trigger")
async def preview_trigger(
    request: Request,
    pipeline: str = "tf",
    location: str = "bottom-right",
    alpha: float = 1.0,
    scale: float = 0.4,
):
    runtime: SessionRuntime = request.state.session_runtime
    pipeline_key = _as_text(pipeline, "tf").lower()
    if pipeline_key not in {"tf", "torch"}:
        return JSONResponse({"success": False, "error": f"Unsupported pipeline: {pipeline}"}, status_code=400)

    trigger_image, trigger_mask = runtime.get_trigger_pair(pipeline_key)
    image, info = legacy.ui_preview_trigger(trigger_image, trigger_mask, _as_text(location, "bottom-right"), _as_float(alpha, 1.0), _as_float(scale, 0.4))
    preview_item = None
    if image is not None:
        preview_item = {
            "id": f"{pipeline_key}-trigger-effect",
            "src": _image_to_data_url(image),
            "caption": f"location={_as_text(location, 'bottom-right')} | alpha={_as_float(alpha, 1.0):.2f} | scale={_as_float(scale, 0.4):.2f}",
        }
    return {
        "success": image is not None,
        "preview_item": preview_item,
        "info": _markdown_to_text(info),
    }


@api.post("/api/load-tabular")
async def load_tabular(
    request: Request,
    file: UploadFile = File(...),
    label_column: str = Form(""),
    val_ratio: float = Form(0.1),
    test_ratio: float = Form(0.2),
):
    runtime: SessionRuntime = request.state.session_runtime
    file_path = _save_upload(file, "tabular", runtime.upload_root)
    runtime.state.tabular_display_name = Path(file.filename or file_path.name).name
    status_md, preview_df, _ = legacy.ui_load_tabular(
        _file_obj(file_path),
        label_column,
        val_ratio,
        test_ratio,
        legacy._generate_run_seed(),
    )
    success = runtime.state.tabular_splits is not None
    return {
        "success": success,
        "message": _prefer_display_name_in_text(_markdown_to_text(status_md), file_path, runtime.state.tabular_display_name or ""),
        "preview_html": _render_table(preview_df),
        "num_classes": int(getattr(runtime.state.tabular_splits, "num_classes", 0) or 0),
    }


@api.get("/api/preview-tabular")
async def preview_tabular(request: Request, split: str = "train", rows: int = 16):
    preview_df = legacy.ui_refresh_tabular_preview(_as_text(split, "train"), _as_int(rows, 16))
    return {
        "success": request.state.session_runtime.state.tabular_splits is not None,
        "preview_html": _render_table(preview_df),
    }


@api.post("/api/validate-h5")
async def validate_h5(
    request: Request,
    file: UploadFile = File(...),
    use_logits: bool = Form(False),
):
    runtime: SessionRuntime = request.state.session_runtime
    runtime.state.art_classifier = None
    runtime.state.keras_info = None
    runtime.state.h5_path = None
    file_path = _save_upload(file, "keras", runtime.upload_root)
    runtime.state.h5_display_name = Path(file.filename or file_path.name).name
    status_md, feature_dropdown, feature_hint, *_ = legacy.ui_load_h5(_file_obj(file_path), use_logits, include_summary=False)
    success = runtime.state.art_classifier is not None and runtime.state.keras_info is not None
    keras_summary = None
    if success:
        keras_model = getattr(runtime.state.art_classifier, "model", None)
        if keras_model is not None and hasattr(legacy, "_build_keras_summary_payload"):
            try:
                keras_summary = _serialize_keras_summary(legacy._build_keras_summary_payload(keras_model))
            except Exception:
                keras_summary = None
    return {
        "success": success,
        "message": _prefer_display_name_in_text(_markdown_to_text(status_md), file_path, runtime.state.h5_display_name or ""),
        "keras_summary": keras_summary,
        "feature_layer_choices": _component_choices(feature_dropdown),
        "default_feature_layer": str(_component_value(feature_dropdown) or ""),
        "feature_hint": _markdown_to_text(feature_hint),
    }


@api.post("/api/validate-torch")
async def validate_torch(
    request: Request,
    file: UploadFile = File(...),
    device: str = Form("cpu"),
):
    runtime: SessionRuntime = request.state.session_runtime
    runtime.state.torch_model_path = None
    runtime.state.torch_classifier = None
    runtime.state.torch_info = None
    runtime.state.torch_feature_layers = []
    file_path = _save_upload(file, "torch", runtime.upload_root)
    runtime.state.torch_model_display_name = Path(file.filename or file_path.name).name
    status_md, feature_dropdown, feature_hint, *_ = legacy.ui_validate_torch_model(_file_obj(file_path), device)
    success = runtime.state.torch_classifier is not None and runtime.state.torch_info is not None
    default_attack_code = "fc" if legacy._torch_supports_activation_hooks(runtime.state.torch_info) else "gm"
    return {
        "success": success,
        "message": _prefer_display_name_in_text(_markdown_to_text(status_md), file_path, runtime.state.torch_model_display_name or ""),
        "feature_layer_choices": _component_choices(feature_dropdown),
        "default_feature_layer": str(_component_value(feature_dropdown) or ""),
        "feature_hint": _markdown_to_text(feature_hint),
        "default_attack_code": default_attack_code,
    }


@api.post("/api/validate-svm")
async def validate_svm(
    request: Request,
    mode: str = Form("train_new"),
    file: UploadFile | None = File(None),
    kernel: str = Form("linear"),
    c_value: float = Form(1.0),
    degree: int = Form(3),
    gamma: str = Form("scale"),
    coef0: float = Form(0.0),
    tol: float = Form(0.001),
    max_iter: int = Form(-1),
):
    runtime: SessionRuntime = request.state.session_runtime
    file_path = _save_upload(file, "svm", runtime.upload_root) if file is not None else None
    if _as_text(mode, "train_new") == "load_existing" and file is not None:
        runtime.state.svm_model_display_name = Path(file.filename or file_path.name).name if file_path is not None else ""
    elif _as_text(mode, "train_new") == "train_new":
        runtime.state.svm_model_display_name = None
    file_obj = _file_obj(file_path)
    status_md, _ = legacy.ui_validate_svm_model(
        mode,
        file_obj,
        kernel,
        c_value,
        degree,
        gamma,
        coef0,
        tol,
        max_iter,
    )
    success = runtime.state.svm_validated_signature is not None
    return {
        "success": success,
        "message": _prefer_display_name_in_text(_markdown_to_text(status_md), file_path, runtime.state.svm_model_display_name or ""),
    }


@api.post("/api/upload-trigger")
async def upload_trigger(
    request: Request,
    pipeline: str = Form(...),
    kind: str = Form(...),
    file: UploadFile = File(...),
):
    runtime: SessionRuntime = request.state.session_runtime
    pipeline_key = _as_text(pipeline).lower()
    kind_key = _as_text(kind).lower()
    if pipeline_key not in {"tf", "torch"}:
        return JSONResponse({"success": False, "error": f"Unsupported pipeline: {pipeline}"}, status_code=400)
    if kind_key not in {"image", "mask"}:
        return JSONResponse({"success": False, "error": f"Unsupported trigger asset kind: {kind}"}, status_code=400)

    file_path = _save_upload(file, f"{pipeline_key}_trigger_{kind_key}", runtime.upload_root)
    array = _load_image_array(file_path, is_mask=kind_key == "mask")
    display_name = Path(file.filename or file_path.name).name
    runtime.set_trigger(pipeline_key, kind_key, file_path, array, display_name)
    shape = list(array.shape)
    return {
        "success": True,
        "message": f"{pipeline_key.upper()} trigger {kind_key} uploaded.",
        "pipeline": pipeline_key,
        "kind": kind_key,
        "file_name": display_name,
        "preview_url": _upload_url_for_path(file_path),
        "shape": shape,
    }


def _tf_attack_name(code: str) -> str:
    mapping = {
        "hidden": "Hidden Trigger Backdoor (ART)",
        "clean": "Clean-label Backdoor (ART)",
        "backdoor": "Backdoor Poisoning (ART)",
    }
    return mapping.get(code, code if code in mapping.values() else "Clean-label Backdoor (ART)")


def _torch_attack_name(code: str) -> str:
    mapping = {
        "fc": "Feature Collision (ART, PyTorch)",
        "backdoor": "Backdoor Poisoning (ART, PyTorch)",
        "gm": legacy.TORCH_GM_ATTACK_NAME,
        "sa": legacy.TORCH_SLEEPER_ATTACK_NAME,
    }
    return mapping.get(code, code if code in mapping.values() else legacy.TORCH_GM_ATTACK_NAME)


def _mitigation_types(config: dict[str, Any]) -> list[str]:
    raw = config.get("neuralCleanseMitigationTypes")
    if isinstance(raw, list):
        values = [str(item).strip() for item in raw if str(item).strip()]
        if values:
            return values
    return ["unlearning", "pruning", "filtering"]


def _build_tf_generator(config: dict[str, Any], runtime: SessionRuntime):
    trigger_image, trigger_mask = runtime.get_trigger_pair("tf")
    return legacy.ui_run_full_tf(
        _as_text(config.get("trainMode"), "Normal"),
        _as_text(config.get("maxTrainSamples"), "all"),
        _as_int(config.get("epochs"), 5),
        _as_int(config.get("batchSize"), 32),
        _as_text(config.get("attackTrainInit"), "fine_tune"),
        _as_text(config.get("defenseTrainInit"), "from_scratch"),
        _as_text(config.get("featureLayer"), _default_tf_feature_layer()),
        _as_bool(config.get("useLogits"), False),
        _as_text(config.get("preprocessChoice"), "raw[0,1]"),
        _tf_attack_name(_as_text(config.get("tfAttack"), "clean")),
        _as_text(config.get("targetMode"), "Specific classes"),
        _as_text(config.get("targetLabel"), "0"),
        _as_int(config.get("sourceLabel"), 1),
        _as_float(config.get("poisonFraction"), 0.1),
        _as_bool(config.get("cleanUseRobustProxy"), True),
        _as_int(config.get("cleanProxyEpochs"), 10),
        _as_int(config.get("cleanProxyBatchSize"), 128),
        _as_float(config.get("cleanProxyEps"), 0.031372549),
        _as_float(config.get("cleanProxyEpsStep"), 0.007843137),
        _as_int(config.get("cleanProxyMaxIter"), 7),
        _as_int(config.get("cleanProxyNumRandomInit"), 1),
        trigger_image,
        trigger_mask,
        _as_text(config.get("triggerLocation"), "bottom-right"),
        _as_float(config.get("triggerAlpha"), 1.0),
        _as_float(config.get("triggerScale"), 0.4),
        _as_float(config.get("cleanEps"), 0.3),
        _as_float(config.get("cleanEpsStep"), 0.01),
        _as_int(config.get("cleanMaxIter"), 2000),
        _as_float(config.get("hiddenLearningRate"), 0.01),
        _as_float(config.get("hiddenDecayCoeff"), 0.95),
        _as_int(config.get("hiddenDecayIter"), 2000),
        _as_int(config.get("hiddenMaxIter"), 3000),
        _as_float(config.get("gmPercentPoison"), 0.1),
        _as_float(config.get("gmEpsilon"), 0.1),
        _as_int(config.get("gmMaxTrials"), 8),
        _as_int(config.get("gmMaxEpochs"), 60),
        _as_int(config.get("gmBatchSize"), 128),
        _as_bool(config.get("doSpectral"), False),
        _as_bool(config.get("doActivation"), False),
        _as_int(config.get("activationNbClusters"), 2),
        _as_int(config.get("activationNbDims"), 10),
        _as_text(config.get("activationReduce"), "PCA"),
        _as_text(config.get("activationClusterAnalysis"), "smaller"),
        _as_text(config.get("activationExReThreshold"), ""),
        _as_bool(config.get("doNeuralCleanse"), False),
        _as_int(config.get("ncInputLayer"), 0),
        _as_int(config.get("ncOutputLayer"), 0),
        _as_int(config.get("ncSteps"), 300),
        _as_float(config.get("ncInitCost"), 0.001),
        _as_text(config.get("ncNorm"), "2"),
        _as_float(config.get("ncLearningRate"), 0.1),
        _as_float(config.get("ncAttackSuccessThreshold"), 0.99),
        _as_int(config.get("ncPatience"), 5),
        _as_bool(config.get("ncEarlyStop"), True),
        _as_float(config.get("ncEarlyStopThreshold"), 0.99),
        _as_int(config.get("ncEarlyStopPatience"), 10),
        _as_float(config.get("ncCostMultiplier"), 1.5),
        _mitigation_types(config),
        _as_float(config.get("spectralEpsMultiplier"), 5.0),
        _as_float(config.get("spectralRejectRateTarget"), 0.1),
        _as_float(config.get("activationRejectRateTarget"), 0.1),
    )


def _build_torch_generator(config: dict[str, Any], runtime: SessionRuntime):
    trigger_image, trigger_mask = runtime.get_trigger_pair("torch")
    return legacy.ui_run_full_torch(
        _as_text(config.get("trainMode"), "Normal"),
        _as_text(config.get("maxTrainSamples"), "all"),
        _as_int(config.get("epochs"), 5),
        _as_int(config.get("batchSize"), 32),
        _as_text(config.get("attackTrainInit"), "fine_tune"),
        _as_text(config.get("defenseTrainInit"), "from_scratch"),
        _as_text(config.get("preprocessChoice"), "raw[0,1]"),
        _torch_attack_name(_as_text(config.get("torchAttack"), "gm")),
        _as_text(config.get("featureLayer"), _default_torch_feature_layer()),
        _as_text(config.get("gmTargetSplit"), "train"),
        _as_int(config.get("gmTargetIndex"), 0),
        _as_text(config.get("targetLabel"), "0"),
        _as_int(config.get("sourceLabel"), 1),
        _as_float(config.get("poisonFraction"), 0.1),
        trigger_image,
        trigger_mask,
        _as_text(config.get("triggerLocation"), "bottom-right"),
        _as_float(config.get("triggerAlpha"), 1.0),
        _as_float(config.get("triggerScale"), 0.4),
        _as_float(config.get("fcLearningRate"), 127500.0),
        _as_float(config.get("fcDecayCoeff"), 0.5),
        _as_float(config.get("fcStoppingTol"), 1e-6),
        _as_text(config.get("fcObjThreshold"), ""),
        _as_int(config.get("fcNumOldObj"), 40),
        _as_int(config.get("fcMaxIter"), 500),
        _as_float(config.get("fcSimilarityCoeff"), 256.0),
        _as_text(config.get("fcWatermark"), ""),
        _as_float(config.get("torchGmPercentPoison"), 0.1),
        _as_float(config.get("torchGmEpsilon"), 0.1),
        _as_int(config.get("torchGmMaxTrials"), 3),
        _as_int(config.get("torchGmMaxEpochs"), 50),
        _as_int(config.get("torchGmBatchSize"), 128),
        _as_float(config.get("torchSaPercentPoison"), 0.1),
        100,
        _as_float(config.get("torchSaEpsilon"), 0.062745098),
        _as_int(config.get("torchSaMaxTrials"), 1),
        _as_int(config.get("torchSaMaxEpochs"), 250),
        _as_int(config.get("torchSaBatchSize"), 128),
        _as_bool(config.get("doSpectral"), False),
        _as_bool(config.get("doActivation"), False),
        _as_int(config.get("activationNbClusters"), 2),
        _as_int(config.get("activationNbDims"), 10),
        _as_text(config.get("activationReduce"), "PCA"),
        _as_text(config.get("activationClusterAnalysis"), "smaller"),
        _as_text(config.get("activationExReThreshold"), ""),
        _as_bool(config.get("doNeuralCleanse"), False),
        _as_int(config.get("ncInputLayer"), 0),
        _as_int(config.get("ncOutputLayer"), 0),
        _as_float(config.get("spectralEpsMultiplier"), 5.0),
        _as_float(config.get("spectralRejectRateTarget"), 0.1),
        _as_float(config.get("activationRejectRateTarget"), 0.1),
        _as_float(config.get("torchGmLearningRate"), 0.1),
        _as_float(config.get("torchGmDecayCoeff"), 0.1),
        _as_int(config.get("torchGmDecayIter"), 20),
        _as_float(config.get("torchSaLearningRate"), 0.1),
        _as_float(config.get("torchSaDecayCoeff"), 0.1),
        _as_int(config.get("torchSaDecayIter"), 100),
    )


def _build_svm_generator(config: dict[str, Any], runtime: SessionRuntime):
    svm_model_file = None
    if _as_text(config.get("svmMode"), "train_new") == "load_existing" and runtime.state.svm_info is not None:
        svm_model_file = _file_obj(runtime.state.svm_info.model_path)
    return legacy.ui_run_full_svm(
        _as_text(config.get("trainMode"), "Normal"),
        _as_text(config.get("maxTrainSamples"), "all"),
        _as_text(config.get("svmMode"), "train_new"),
        svm_model_file,
        _as_text(config.get("svmKernel"), "linear"),
        _as_float(config.get("svmC"), 1.0),
        _as_int(config.get("svmDegree"), 3),
        _as_text(config.get("svmGamma"), "scale"),
        _as_float(config.get("svmCoef0"), 0.0),
        _as_float(config.get("svmTol"), 0.001),
        _as_int(config.get("svmMaxIter"), -1),
        _as_float(config.get("svmPoisonStep"), 0.01),
        _as_float(config.get("svmPoisonEps"), 0.5),
        _as_int(config.get("svmPoisonMaxIter"), 100),
        _as_float(config.get("svmPoisonFraction"), 0.05),
        _as_text(config.get("svmPoisonCount"), ""),
        _as_text(config.get("svmSourceClass"), "all"),
        _as_text(config.get("svmTargetClass"), "flip"),
    )


def _build_workflow_generator(request: RunWorkflowRequest, runtime: SessionRuntime):
    pipeline = _as_text(request.pipeline).lower()
    config = dict(request.config or {})
    if pipeline == "tf":
        return _build_tf_generator(config, runtime)
    if pipeline == "torch":
        return _build_torch_generator(config, runtime)
    if pipeline == "svm":
        return _build_svm_generator(config, runtime)
    raise ValueError(f"Unsupported pipeline: {request.pipeline}")


@api.post("/api/run-workflow")
async def run_workflow(request: Request, payload: RunWorkflowRequest):
    runtime: SessionRuntime = request.state.session_runtime
    pipeline = _as_text(payload.pipeline).lower()
    if pipeline not in {"tf", "torch", "svm"}:
        return JSONResponse({"success": False, "error": f"Unsupported pipeline: {payload.pipeline}"}, status_code=400)
    try:
        generator = _build_workflow_generator(payload, runtime)
    except Exception as exc:
        return JSONResponse({"success": False, "error": f"Failed to prepare workflow: {type(exc).__name__}: {exc}"}, status_code=400)
    if not runtime.workflow_manager.start(pipeline, generator):
        return JSONResponse({"success": False, "error": "A workflow is already running."}, status_code=409)
    return {"success": True, "message": f"{pipeline} workflow started."}


@api.get("/api/workflow-status")
async def workflow_status(request: Request):
    runtime: SessionRuntime = request.state.session_runtime
    snapshot = runtime.workflow_manager.snapshot()
    snapshot["stage"] = str(snapshot.get("stage") or runtime.state.workflow_stage or legacy.WORKFLOW_IDLE_STAGE)
    snapshot["progress"] = _normalize_progress_value(snapshot.get("progress") or runtime.state.workflow_progress or 0.0)
    snapshot["checkpoint_info"] = _build_checkpoint_info(
        snapshot.get("pipeline") or runtime.state.workflow_pipeline,
        snapshot.get("progress") or runtime.state.workflow_progress or 0.0,
        snapshot.get("stage") or runtime.state.workflow_stage or legacy.WORKFLOW_IDLE_STAGE,
    )
    snapshot["dataset_ready"] = {
        "image": runtime.state.splits is not None,
        "tabular": runtime.state.tabular_splits is not None,
    }
    snapshot["validated"] = {
        "tf": runtime.state.art_classifier is not None and runtime.state.keras_info is not None,
        "torch": runtime.state.torch_classifier is not None and runtime.state.torch_info is not None,
        "svm": runtime.state.svm_validated_signature is not None,
    }
    snapshot["trigger_ready"] = {
        pipeline: {
            kind: runtime.trigger_arrays[pipeline][kind] is not None
            for kind in ("image", "mask")
        }
        for pipeline in ("tf", "torch")
    }
    snapshot["trigger_files"] = {
        pipeline: {
            kind: runtime.trigger_display_names[pipeline][kind]
            or (Path(runtime.trigger_paths[pipeline][kind]).name if runtime.trigger_paths[pipeline][kind] else "")
            for kind in ("image", "mask")
        }
        for pipeline in ("tf", "torch")
    }
    snapshot["trigger_preview_urls"] = {
        pipeline: {
            kind: _upload_url_for_path(runtime.trigger_paths[pipeline][kind]) if runtime.trigger_paths[pipeline][kind] else ""
            for kind in ("image", "mask")
        }
        for pipeline in ("tf", "torch")
    }
    return snapshot


@api.post("/api/interrupt-workflow")
async def interrupt_workflow(request: Request):
    runtime: SessionRuntime = request.state.session_runtime
    if not runtime.workflow_manager.is_running():
        return JSONResponse({"success": False, "error": "No workflow is currently running."}, status_code=409)

    snapshot = runtime.workflow_manager.snapshot()
    if snapshot.get("interrupt_confirmed"):
        message = str(snapshot.get("interrupt_notice") or "Interrupt already confirmed. Waiting for a safe checkpoint.")
        return {"success": True, "message": message}
    if snapshot.get("interrupt_requested"):
        message = str(snapshot.get("interrupt_notice") or "Interrupt already requested. Confirm to stop the workflow.")
        return {"success": True, "message": message}

    if runtime.state.workflow_running and runtime.state.workflow_pipeline:
        updates = legacy.ui_request_interrupt()
        message = _markdown_to_text(updates[1] if len(updates) > 1 else "Interrupt requested.")
    else:
        pipeline_label = legacy._workflow_pipeline_label(snapshot.get("pipeline"))
        stage_label = str(snapshot.get("stage") or "Starting")
        message = (
            f"Interrupt the current {pipeline_label} workflow? Current stage: {stage_label}. "
            "After confirmation, the workflow will stop at the next safe checkpoint and the execution panel will reset to Idle."
        )
    runtime.workflow_manager.note_interrupt_request(message)
    return {"success": True, "message": message}


@api.post("/api/confirm-interrupt")
async def confirm_interrupt(request: Request):
    runtime: SessionRuntime = request.state.session_runtime
    if not runtime.workflow_manager.is_running():
        return JSONResponse({"success": False, "error": "No workflow is currently running."}, status_code=409)

    snapshot = runtime.workflow_manager.snapshot()
    if snapshot.get("interrupt_confirmed"):
        message = str(snapshot.get("interrupt_notice") or "Interrupt already confirmed. Waiting for a safe checkpoint.")
        return {"success": True, "message": message}

    if runtime.state.workflow_running and runtime.state.workflow_pipeline:
        updates = legacy.ui_confirm_interrupt_request()
        message = _markdown_to_text(updates[12] if len(updates) > 12 else "Interrupt confirmed. Waiting for a safe checkpoint.")
    else:
        pipeline_label = legacy._workflow_pipeline_label(snapshot.get("pipeline"))
        stage_label = str(snapshot.get("stage") or "Starting")
        message = (
            f"Interrupt confirmed for the current {pipeline_label} workflow. "
            f"Waiting for a safe checkpoint from stage: {stage_label}."
        )
    runtime.workflow_manager.arm_interrupt(message)
    return {"success": True, "message": message}


@api.post("/api/cancel-interrupt")
async def cancel_interrupt(request: Request):
    runtime: SessionRuntime = request.state.session_runtime
    legacy.ui_cancel_interrupt_request()
    runtime.workflow_manager.clear_interrupt("")
    return {"success": True, "message": "Interrupt request cancelled."}


@api.post("/api/ai-analyze")
async def ai_analyze(request: Request):
    runtime: SessionRuntime = request.state.session_runtime
    if runtime.state.last_run_metrics is None or runtime.state.last_run_pipeline is None:
        return JSONResponse({"success": False, "error": "No completed run is available yet."}, status_code=409)
    report = generate_poison_report(runtime.state.last_run_pipeline, runtime.state.last_run_metrics)
    return {"success": True, "report": report}
