"""Perceptron forward pass: net = sum(x_i * w_i) + b and step activation."""
from typing import Tuple
import numpy as np

from ....calculation_engine.activation_engine import bipolar_step, step
from ....calculation_engine.numeric_engine import weighted_sum


def perceptron_forward(
    x: np.ndarray,
    weights: np.ndarray,
    bias: float,
    threshold: float = 0.0,
    bipolar: bool = False,
) -> Tuple[float, float]:
    net = weighted_sum(x, weights, bias)
    y_hat = float(bipolar_step(net, threshold=threshold)) if bipolar else float(step(net, threshold=threshold))
    return net, y_hat
