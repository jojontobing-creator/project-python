"""LVQ1 prototype update rule."""
from typing import Any, Tuple
import numpy as np


def lvq_update(
    x: np.ndarray,
    prototypes: np.ndarray,
    prototype_classes: np.ndarray,
    winner_idx: int,
    target_class: Any,
    learning_rate: float = 0.2,
) -> Tuple[np.ndarray, bool]:
    new_protos = prototypes.copy()
    is_match = prototype_classes[winner_idx] == target_class
    w_old = new_protos[winner_idx]
    diff = np.asarray(x, dtype=float) - w_old
    if is_match:
        new_protos[winner_idx] = w_old + learning_rate * diff
    else:
        new_protos[winner_idx] = w_old - learning_rate * diff
    return new_protos, bool(is_match)
