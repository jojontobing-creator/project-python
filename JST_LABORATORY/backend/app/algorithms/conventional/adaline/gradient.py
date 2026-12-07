"""Adaline linear output and LMS squared error gradient."""
from typing import Tuple
import numpy as np

from ....calculation_engine.numeric_engine import half_squared_error, weighted_sum


def adaline_forward_and_error(x: np.ndarray, weights: np.ndarray, bias: float, target: float) -> Tuple[float, float, float]:
    y = weighted_sum(x, weights, bias)
    error = float(target) - y
    loss = half_squared_error(float(target), y)
    return y, error, loss
