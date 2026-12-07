"""General math helpers."""
from typing import List
import numpy as np


def safe_float(val: float, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except Exception:
        return default


def to_list(arr: np.ndarray, precision: int = 6) -> List:
    return np.round(np.asarray(arr, dtype=float), precision).tolist()
