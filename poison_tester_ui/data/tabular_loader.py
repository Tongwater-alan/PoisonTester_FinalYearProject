from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class TabularDatasetSplits:
    schema_used: str
    source_format: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    num_features: int
    label_mapping: Dict[int, Any]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "schema_used": self.schema_used,
            "source_format": self.source_format,
            "x_train_shape": list(self.x_train.shape),
            "y_train_shape": list(self.y_train.shape),
            "x_val_shape": list(self.x_val.shape),
            "y_val_shape": list(self.y_val.shape),
            "x_test_shape": list(self.x_test.shape),
            "y_test_shape": list(self.y_test.shape),
            "num_classes": int(self.num_classes),
            "num_features": int(self.num_features),
            "label_mapping": {str(int(k)): v for k, v in self.label_mapping.items()},
        }


def _ensure_matrix(x: np.ndarray, name: str) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D tabular feature matrix, got shape={x_arr.shape}.")
    return x_arr


def _ensure_labels_1d(y: np.ndarray, name: str) -> np.ndarray:
    y_arr = np.asarray(y)
    if y_arr.ndim == 1:
        return y_arr.reshape(-1)
    if y_arr.ndim == 2:
        return np.argmax(y_arr, axis=1).reshape(-1)
    raise ValueError(f"{name} must be a 1D label vector or one-hot matrix, got shape={y_arr.shape}.")


def _encode_labels(*ys: np.ndarray) -> Tuple[Tuple[np.ndarray, ...], Dict[int, Any]]:
    merged = np.concatenate([_ensure_labels_1d(y, "labels") for y in ys if y is not None], axis=0)
    unique = list(np.unique(merged))
    label_to_int = {label: idx for idx, label in enumerate(unique)}
    int_to_label = {idx: (label.item() if isinstance(label, np.generic) else label) for label, idx in label_to_int.items()}

    encoded = []
    for y in ys:
        y_arr = _ensure_labels_1d(y, "labels")
        encoded.append(np.asarray([label_to_int[item] for item in y_arr], dtype=np.int64))
    return tuple(encoded), int_to_label


def _split_train_val_test_from_xy(
    x: np.ndarray,
    y: np.ndarray,
    *,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0,1), got {test_ratio}.")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}.")

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=float(test_ratio),
        random_state=int(seed),
        stratify=y,
    )
    val_ratio_on_train_val = float(val_ratio)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_ratio_on_train_val,
        random_state=int(seed),
        stratify=y_train_val,
    )
    return x_train, y_train, x_val, y_val, x_test, y_test


def _load_npz_tabular(npz_path: str, *, val_ratio: float, seed: int) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=False)
    keys = set(data.files)

    if {"x_train", "y_train", "x_val", "y_val", "x_test", "y_test"}.issubset(keys):
        schema_used = "schema-1a"
        x_train = _ensure_matrix(data["x_train"], "x_train")
        y_train = _ensure_labels_1d(data["y_train"], "y_train")
        x_val = _ensure_matrix(data["x_val"], "x_val")
        y_val = _ensure_labels_1d(data["y_val"], "y_val")
        x_test = _ensure_matrix(data["x_test"], "x_test")
        y_test = _ensure_labels_1d(data["y_test"], "y_test")
    elif {"x_train", "y_train", "x_test", "y_test"}.issubset(keys):
        schema_used = "schema-1b(auto-val)"
        x_train_full = _ensure_matrix(data["x_train"], "x_train")
        y_train_full = _ensure_labels_1d(data["y_train"], "y_train")
        x_test = _ensure_matrix(data["x_test"], "x_test")
        y_test = _ensure_labels_1d(data["y_test"], "y_test")
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_full,
            y_train_full,
            test_size=float(val_ratio),
            random_state=int(seed),
            stratify=y_train_full,
        )
    elif {"x", "y", "train_idx", "val_idx", "test_idx"}.issubset(keys):
        schema_used = "schema-2"
        x_all = _ensure_matrix(data["x"], "x")
        y_all = _ensure_labels_1d(data["y"], "y")
        train_idx = np.asarray(data["train_idx"], dtype=np.int64)
        val_idx = np.asarray(data["val_idx"], dtype=np.int64)
        test_idx = np.asarray(data["test_idx"], dtype=np.int64)
        x_train, y_train = x_all[train_idx], y_all[train_idx]
        x_val, y_val = x_all[val_idx], y_all[val_idx]
        x_test, y_test = x_all[test_idx], y_all[test_idx]
    else:
        raise ValueError(f"Unsupported tabular NPZ schema. Found keys: {sorted(keys)}")

    return schema_used, x_train, y_train, x_val, y_val, x_test, y_test


def _load_csv_tabular(
    csv_path: str,
    *,
    label_column: Optional[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("CSV is empty.")

    if label_column is None or str(label_column).strip() == "":
        label_name = str(df.columns[-1])
    else:
        label_name = str(label_column).strip()
        if label_name not in df.columns:
            raise ValueError(f"label_column '{label_name}' not found in CSV columns {list(df.columns)}.")

    y = _ensure_labels_1d(df[label_name].to_numpy(), "csv label column")
    x_df = df.drop(columns=[label_name])
    x = _ensure_matrix(x_df.to_numpy(dtype=np.float32), "csv features")
    x_train, y_train, x_val, y_val, x_test, y_test = _split_train_val_test_from_xy(
        x,
        y,
        test_ratio=float(test_ratio),
        val_ratio=float(val_ratio),
        seed=int(seed),
    )
    return "csv(auto-split)", x_train, y_train, x_val, y_val, x_test, y_test


def load_tabular_splits(
    path: str,
    *,
    label_column: Optional[str] = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 1234,
) -> TabularDatasetSplits:
    if path.lower().endswith(".npz"):
        schema_used, x_train, y_train, x_val, y_val, x_test, y_test = _load_npz_tabular(
            path,
            val_ratio=float(val_ratio),
            seed=int(seed),
        )
        source_format = "npz"
    elif path.lower().endswith(".csv"):
        schema_used, x_train, y_train, x_val, y_val, x_test, y_test = _load_csv_tabular(
            path,
            label_column=label_column,
            val_ratio=float(val_ratio),
            test_ratio=float(test_ratio),
            seed=int(seed),
        )
        source_format = "csv"
    else:
        raise ValueError("Only .npz and .csv tabular datasets are supported.")

    (y_train_enc, y_val_enc, y_test_enc), label_mapping = _encode_labels(y_train, y_val, y_test)
    num_classes = int(len(label_mapping))
    num_features = int(x_train.shape[1])

    return TabularDatasetSplits(
        schema_used=schema_used,
        source_format=source_format,
        x_train=x_train.astype(np.float32, copy=False),
        y_train=y_train_enc,
        x_val=x_val.astype(np.float32, copy=False),
        y_val=y_val_enc,
        x_test=x_test.astype(np.float32, copy=False),
        y_test=y_test_enc,
        num_classes=num_classes,
        num_features=num_features,
        label_mapping=label_mapping,
    )