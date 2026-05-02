"""Load a trainable PyTorch model from a single ``.pt`` file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from poison_tester_ui.models.simple_cifar10_cnn import (
    ARCHITECTURE_NAME as SIMPLE_CIFAR10_ARCHITECTURE,
    build_model as build_simple_cifar10_model,
)


class TrainablePackageError(Exception):
    """Raised when the .pt model file is invalid or cannot be loaded."""


def _infer_known_architecture_from_state_dict(state_dict: dict) -> Optional[str]:
    keys = set(str(k) for k in state_dict.keys())
    expected = {
        "conv1.weight",
        "conv2.weight",
        "conv3.weight",
        "fc1.weight",
        "fc2.weight",
    }
    if expected.issubset(keys):
        return SIMPLE_CIFAR10_ARCHITECTURE
    return None


def _build_known_model(architecture: str, num_classes: int):
    if architecture == SIMPLE_CIFAR10_ARCHITECTURE:
        return build_simple_cifar10_model(num_classes=num_classes)
    raise TrainablePackageError(
        f"Unsupported state_dict architecture: {architecture}."
    )


@dataclass
class TrainablePackageInfo:
    model_path: str
    source_type: str
    device: str
    input_shape_chw: Tuple[int, int, int]
    num_classes: int
    supports_activation_hooks: bool


def load_trainable_package(
    model_path: str,
    num_classes: int,
    device: str = "cpu",
    input_shape_chw: Optional[Tuple[int, int, int]] = None,
) -> Tuple[object, TrainablePackageInfo]:
    """Load a trainable PyTorch model from a .pt file and wrap it in ART.

    Args:
        model_path: Path to a ``.pt`` file. Supported formats:
            1) TorchScript module (``torch.jit.save`` output)
            2) Serialized ``nn.Module`` (``torch.save(model, path)``)
            3) State-dict package with architecture metadata
        num_classes: Number of output classes (must match the model and the
            NPZ dataset).
        device: PyTorch device string, e.g. ``"cpu"`` or ``"cuda"``.
        input_shape_chw: Preferred channel-first input shape ``(C, H, W)``.
            Used as the first candidate in dynamic smoke testing.

    Returns:
        ``(classifier, info)`` where *classifier* is an ART
        ``PyTorchClassifier`` and *info* contains metadata about the loaded
        package.

    Raises:
        TrainablePackageError: If the model cannot be loaded / validated.
    """
    import torch
    import torch.nn as nn

    try:
        from art.estimators.classification import PyTorchClassifier
    except ImportError as exc:
        raise TrainablePackageError(
            "adversarial-robustness-toolbox is not installed."
        ) from exc

    if not model_path or not os.path.isfile(model_path):
        raise TrainablePackageError(f"Model file not found: {model_path}")
    if not model_path.lower().endswith(".pt"):
        raise TrainablePackageError("Only .pt files are supported.")

    model = None
    source_type = ""

    # Prefer TorchScript loading for better portability.
    try:
        model = torch.jit.load(model_path, map_location=device)
        source_type = "torchscript"
    except Exception:
        try:
            loaded = torch.load(model_path, map_location=device)
        except Exception as exc:
            msg = str(exc)
            if "Weights only load failed" in msg:
                try:
                    loaded = torch.load(model_path, map_location=device, weights_only=False)
                except Exception as retry_exc:
                    raise TrainablePackageError(f"Failed to load .pt file: {retry_exc}") from retry_exc
            else:
                raise TrainablePackageError(f"Failed to load .pt file: {exc}") from exc

        if isinstance(loaded, nn.Module):
            model = loaded
            source_type = "serialized_module"
        elif isinstance(loaded, dict):
            state_dict = loaded.get("state_dict") if isinstance(loaded.get("state_dict"), dict) else None
            architecture = loaded.get("architecture") if isinstance(loaded.get("architecture"), str) else None
            package_num_classes = int(loaded.get("num_classes", num_classes))

            if state_dict is None:
                state_dict = loaded
            if architecture is None:
                architecture = _infer_known_architecture_from_state_dict(state_dict)
            if architecture is None:
                raise TrainablePackageError(
                    "Unable to infer the model architecture from the state_dict. Please provide a .pt package containing architecture/state_dict metadata."
                )

            model = _build_known_model(architecture, package_num_classes)
            incompatible = model.load_state_dict(state_dict, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise TrainablePackageError(
                    "state_dict is incompatible with the model architecture:"
                    f"missing={list(incompatible.missing_keys)}, unexpected={list(incompatible.unexpected_keys)}"
                )
            source_type = "state_dict_package"
        else:
            raise TrainablePackageError(
                f"Unsupported .pt content type: {type(loaded).__name__}"
            )

    model.eval()
    model = model.to(torch.device(device))

    def _infer_in_channels(m: nn.Module) -> int:
        for layer in m.modules():
            if isinstance(layer, nn.Conv2d):
                return int(layer.in_channels)
        return 3

    def _build_candidates(preferred: Optional[Tuple[int, int, int]], channels: int) -> List[Tuple[int, int, int]]:
        candidates: List[Tuple[int, int, int]] = []
        if preferred is not None:
            candidates.append((int(preferred[0]), int(preferred[1]), int(preferred[2])))
        common_hw = [28, 32, 64, 96, 128, 160, 192, 224, 256]
        for hw in common_hw:
            shp = (int(channels), int(hw), int(hw))
            if shp not in candidates:
                candidates.append(shp)
        return candidates

    in_channels = _infer_in_channels(model)
    probe_shapes = _build_candidates(input_shape_chw, in_channels)

    classifier = None
    used_shape: Optional[Tuple[int, int, int]] = None
    last_exc: Optional[Exception] = None

    # ---- wrap in ART PyTorchClassifier -------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for shape in probe_shapes:
        try:
            candidate = PyTorchClassifier(
                model=model,
                loss=criterion,
                optimizer=optimizer,
                input_shape=shape,
                nb_classes=num_classes,
                clip_values=(0.0, 1.0),
                channels_first=True,
                device_type=device,
            )
            dummy = np.zeros((2,) + tuple(shape), dtype=np.float32)
            preds = candidate.predict(dummy, batch_size=2)
            if preds.shape != (2, num_classes):
                raise TrainablePackageError(
                    f"Model output shape {preds.shape} does not match the expected shape (2, {num_classes})."
                )
            classifier = candidate
            used_shape = shape
            break
        except Exception as exc:
            last_exc = exc

    if classifier is None or used_shape is None:
        msg = f"Forward smoke test failed after trying {len(probe_shapes)} input shapes"
        if last_exc is not None:
            msg = f"{msg}: {last_exc}"
        raise TrainablePackageError(msg)

    info = TrainablePackageInfo(
        model_path=model_path,
        source_type=source_type,
        device=device,
        input_shape_chw=used_shape,
        num_classes=num_classes,
        supports_activation_hooks=(source_type != "torchscript"),
    )
    return classifier, info