"""Adaline Delta / Widrow-Hoff weight update."""
from typing import Tuple
import numpy as np


def adaline_update(
    x: np.ndarray,
    weights: np.ndarray,
    bias: float,
    error: float,
    learning_rate: float = 0.05,
) -> Tuple[np.ndarray, float]:
    new_weights = weights + learning_rate * error * np.asarray(x, dtype=float)
    new_bias = float(bias) + learning_rate * error
    return new_weights, new_bias
