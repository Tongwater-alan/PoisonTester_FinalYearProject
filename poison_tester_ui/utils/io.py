import json
import os
import tempfile
import zipfile
from typing import Any, Dict

import numpy as np

_RUN_ARCHIVE_EXCLUDED_FILES = {
    os.path.join("artifacts", "defense", "defended_model_package.zip").replace("\\", "/"),
}
_RUN_ARCHIVE_EXCLUDED_PREFIXES = (
    os.path.join("artifacts", "defense", "defended_model_package").replace("\\", "/") + "/",
)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, set):
        return [_to_jsonable(item) for item in sorted(value, key=repr)]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2, ensure_ascii=False)


def _include_in_run_archive(rel_path: str) -> bool:
    normalized = str(rel_path).replace("\\", "/")
    if normalized in _RUN_ARCHIVE_EXCLUDED_FILES:
        return False
    return not any(normalized.startswith(prefix) for prefix in _RUN_ARCHIVE_EXCLUDED_PREFIXES)

def zip_dir(dir_path: str) -> str:
    dir_path = os.path.abspath(dir_path)
    zip_path = dir_path.rstrip("/\\") + ".zip"
    zip_parent = os.path.dirname(zip_path) or "."
    fd, tmp_zip_path = tempfile.mkstemp(prefix=".tmp_run_", suffix=".zip", dir=zip_parent)
    os.close(fd)

    try:
        with zipfile.ZipFile(tmp_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(dir_path):
                for fn in files:
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, dir_path)
                    if not _include_in_run_archive(rel):
                        continue
                    zf.write(full, rel)
        os.replace(tmp_zip_path, zip_path)
    finally:
        if os.path.exists(tmp_zip_path):
            os.remove(tmp_zip_path)

    return zip_path