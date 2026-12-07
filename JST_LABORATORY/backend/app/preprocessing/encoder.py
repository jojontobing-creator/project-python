"""Target and categorical encoding (label, bipolar {-1, +1}, one-hot)."""
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def encode_targets(
    series: pd.Series,
    task_type: str = "classification",
    scheme: str = "label",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if task_type == "regression":
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        return vals, {"scheme": "numeric", "classes": [], "mapping": {}}

    raw_vals = series.astype(str).str.strip().tolist()
    unique_classes = sorted(set(raw_vals), key=lambda v: (not _is_num(v), float(v) if _is_num(v) else v))
    class_to_idx = {cls: i for i, cls in enumerate(unique_classes)}
    indices = np.array([class_to_idx[v] for v in raw_vals], dtype=int)

    if scheme == "bipolar" and len(unique_classes) == 2:
        encoded = np.where(indices == 1, 1.0, -1.0)
        mapping = {unique_classes[0]: -1, unique_classes[1]: 1}
    elif scheme == "onehot":
        n_cls = len(unique_classes)
        encoded = np.eye(n_cls, dtype=float)[indices]
        mapping = class_to_idx
    else:
        encoded = indices.astype(float)
        mapping = class_to_idx

    return encoded, {
        "scheme": scheme,
        "classes": unique_classes,
        "num_classes": len(unique_classes),
        "mapping": mapping,
    }


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
