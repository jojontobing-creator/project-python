"""Perceptron weight and bias update rule: w_new = w_old + eta * (t - y_hat) * x."""
from typing import Tuple
import numpy as np


def perceptron_update(
    x: np.ndarray,
    weights: np.ndarray,
    bias: float,
    target: float,
    y_hat: float,
    learning_rate: float = 0.1,
) -> Tuple[np.ndarray, float, float]:
    error = float(target) - float(y_hat)
    if error == 0.0:
        return weights.copy(), float(bias), error
    new_weights = weights + learning_rate * error * np.asarray(x, dtype=float)
    new_bias = float(bias) + learning_rate * error
    return new_weights, new_bias, error
