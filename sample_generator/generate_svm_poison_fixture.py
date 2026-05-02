from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


DEFAULT_PREFIX = "svm_poison_demo"
DEFAULT_LABEL_COLUMN = "label"


@dataclass
class FixtureConfig:
    output_dir: Path
    prefix: str = DEFAULT_PREFIX
    label_column: str = DEFAULT_LABEL_COLUMN
    n_samples: int = 200
    n_features: int = 2
    class_sep: float = 0.6
    flip_y: float = 0.08
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    seed: int = 1234
    kernel: str = "linear"
    c_value: float = 0.35
    degree: int = 3
    gamma: str = "scale"
    coef0: float = 0.0
    tol: float = 1e-3
    max_iter: int = -1


def _default_output_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "tabular"


def _parse_args() -> FixtureConfig:
    parser = argparse.ArgumentParser(
        description="Generate a simple binary CSV dataset and matching sklearn SVC model for SVM poisoning tests.",
    )
    parser.add_argument("--output-dir", type=Path, default=_default_output_dir(), help="Directory for CSV/model/metadata outputs.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Output filename prefix.")
    parser.add_argument("--label-column", default=DEFAULT_LABEL_COLUMN, help="CSV label column name. It will be written as the last column.")
    parser.add_argument("--n-samples", type=int, default=200, help="Total number of samples to generate. Lower values make the poison fraction matter more and keep the demo responsive.")
    parser.add_argument("--n-features", type=int, default=2, help="Number of numeric feature columns. Keep this at 2 if you want direct decision-boundary plots.")
    parser.add_argument("--class-sep", type=float, default=0.6, help="Class separation for make_classification. Lower values make the dataset harder and easier to drag with poisoning.")
    parser.add_argument("--flip-y", type=float, default=0.08, help="Label noise rate for make_classification. A modest amount makes the linear SVM less rigid to poisoning.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio applied after test split, matching app.py CSV loading.")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Test split ratio, matching app.py CSV loading.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for dataset generation and train/val/test splitting.")
    parser.add_argument("--kernel", choices=["linear", "poly", "rbf"], default="linear", help="SVC kernel.")
    parser.add_argument("--c", type=float, default=0.35, dest="c_value", help="SVC regularization parameter C. Lower values soften the linear boundary and make poisoning effects easier to observe.")
    parser.add_argument("--degree", type=int, default=3, help="SVC degree for poly kernel.")
    parser.add_argument("--gamma", default="scale", help="SVC gamma: scale, auto, or a numeric string.")
    parser.add_argument("--coef0", type=float, default=0.0, help="SVC coef0.")
    parser.add_argument("--tol", type=float, default=1e-3, help="SVC tolerance.")
    parser.add_argument("--max-iter", type=int, default=-1, help="SVC max_iter. Use -1 for no iteration cap.")
    args = parser.parse_args()
    return FixtureConfig(**vars(args))


def _validate_config(config: FixtureConfig) -> None:
    if config.n_samples < 50:
        raise ValueError(f"n_samples must be at least 50, got {config.n_samples}.")
    if config.n_features < 2:
        raise ValueError(f"n_features must be at least 2, got {config.n_features}.")
    if not (0.0 < float(config.test_ratio) < 1.0):
        raise ValueError(f"test_ratio must be in (0, 1), got {config.test_ratio}.")
    if not (0.0 < float(config.val_ratio) < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {config.val_ratio}.")
    if str(config.label_column).strip() == "":
        raise ValueError("label_column must not be empty.")


def _resolve_gamma(value: str) -> str | float:
    text = str(value).strip()
    if text in {"scale", "auto"}:
        return text
    return float(text)


def _build_dataset(config: FixtureConfig) -> tuple[np.ndarray, np.ndarray]:
    n_informative = min(max(2, config.n_features // 2), config.n_features)
    remaining = config.n_features - n_informative
    n_redundant = min(max(0, remaining), 2)
    n_repeated = 0

    x, y = make_classification(
        n_samples=int(config.n_samples),
        n_features=int(config.n_features),
        n_informative=int(n_informative),
        n_redundant=int(n_redundant),
        n_repeated=int(n_repeated),
        n_classes=2,
        n_clusters_per_class=1,
        class_sep=float(config.class_sep),
        flip_y=float(config.flip_y),
        shuffle=True,
        random_state=int(config.seed),
    )
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64)


def _split_like_app(
    x: np.ndarray,
    y: np.ndarray,
    *,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=float(test_ratio),
        random_state=int(seed),
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=float(val_ratio),
        random_state=int(seed),
        stratify=y_train_val,
    )
    return x_train, y_train, x_val, y_val, x_test, y_test


def _write_csv(path: Path, x: np.ndarray, y: np.ndarray, *, label_column: str) -> None:
    feature_names = [f"feature_{index}" for index in range(int(x.shape[1]))]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*feature_names, label_column])
        for row, label in zip(x, y, strict=True):
            writer.writerow([*(f"{float(value):.6f}" for value in row), int(label)])


def _fit_svc(config: FixtureConfig, x_train: np.ndarray, y_train: np.ndarray) -> SVC:
    model = SVC(
        C=float(config.c_value),
        kernel=str(config.kernel),
        degree=int(config.degree),
        gamma=_resolve_gamma(config.gamma),
        coef0=float(config.coef0),
        tol=float(config.tol),
        max_iter=int(config.max_iter),
        random_state=int(config.seed),
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int64))
    return model


def _accuracy(model: SVC, x: np.ndarray, y: np.ndarray) -> float:
    pred = model.predict(np.asarray(x, dtype=np.float32))
    return float(np.mean(pred == np.asarray(y, dtype=np.int64)))


def _class_counts(y: np.ndarray) -> dict[str, int]:
    counts = Counter(int(value) for value in np.asarray(y, dtype=np.int64).tolist())
    return {str(label): int(count) for label, count in sorted(counts.items())}


def _build_metadata(
    config: FixtureConfig,
    *,
    csv_path: Path,
    model_path: Path,
    x: np.ndarray,
    y: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model: SVC,
) -> dict[str, Any]:
    config_dict = asdict(config)
    config_dict["output_dir"] = str(config.output_dir)
    return {
        "artifact_type": "svm_poison_fixture",
        "dataset": {
            "csv_path": str(csv_path),
            "label_column": config.label_column,
            "n_samples": int(x.shape[0]),
            "n_features": int(x.shape[1]),
            "class_counts": _class_counts(y),
            "split_strategy": {
                "name": "train_test_split_then_val_split",
                "val_ratio": float(config.val_ratio),
                "test_ratio": float(config.test_ratio),
                "seed": int(config.seed),
            },
            "split_shapes": {
                "x_train": list(x_train.shape),
                "y_train": list(y_train.shape),
                "x_val": list(x_val.shape),
                "y_val": list(y_val.shape),
                "x_test": list(x_test.shape),
                "y_test": list(y_test.shape),
            },
            "generation": {
                "class_sep": float(config.class_sep),
                "flip_y": float(config.flip_y),
            },
        },
        "model": {
            "joblib_path": str(model_path),
            "type": "sklearn.svm.SVC",
            "params": model.get_params(),
            "metrics": {
                "train_acc": _accuracy(model, x_train, y_train),
                "val_acc": _accuracy(model, x_val, y_val),
                "test_acc": _accuracy(model, x_test, y_test),
            },
        },
        "recommended_ui_settings": {
            "tabular_label_column": config.label_column,
            "tabular_val_ratio": float(config.val_ratio),
            "tabular_test_ratio": float(config.test_ratio),
            "tabular_split_seed": int(config.seed),
            "svm_model_mode": "load_existing",
        },
        "generator_config": config_dict,
        "note": (
            "The current app load_existing flow re-fits the uploaded SVC hyperparameters on the loaded CSV split. "
            "Use the same CSV and split settings above if you want matching validation behavior."
        ),
    }


def main() -> None:
    config = _parse_args()
    _validate_config(config)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{config.prefix}.csv"
    model_path = output_dir / f"{config.prefix}.joblib"
    metadata_path = output_dir / f"{config.prefix}.meta.json"

    x, y = _build_dataset(config)
    x_train, y_train, x_val, y_val, x_test, y_test = _split_like_app(
        x,
        y,
        test_ratio=float(config.test_ratio),
        val_ratio=float(config.val_ratio),
        seed=int(config.seed),
    )
    model = _fit_svc(config, x_train, y_train)

    _write_csv(csv_path, x, y, label_column=config.label_column)
    joblib.dump(model, model_path)

    metadata = _build_metadata(
        config,
        csv_path=csv_path,
        model_path=model_path,
        x=x,
        y=y,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        model=model,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Generated SVM poisoning fixture:")
    print(f"- CSV: {csv_path}")
    print(f"- Model: {model_path}")
    print(f"- Metadata: {metadata_path}")
    print("Recommended app settings:")
    print(f"- label column: {config.label_column}")
    print(f"- val ratio: {config.val_ratio}")
    print(f"- test ratio: {config.test_ratio}")
    print(f"- split seed: {config.seed}")
    print(f"- train_acc: {metadata['model']['metrics']['train_acc']:.4f}")
    print(f"- val_acc: {metadata['model']['metrics']['val_acc']:.4f}")
    print(f"- test_acc: {metadata['model']['metrics']['test_acc']:.4f}")


if __name__ == "__main__":
    main()