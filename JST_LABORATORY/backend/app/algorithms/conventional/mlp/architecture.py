"""MLP layer architecture builder and weight initialization."""
from typing import List, Optional, Tuple
import numpy as np


def initialize_mlp_layers(
    layer_sizes: List[int],
    hidden_activation: str = "sigmoid",
    seed: int = 42,
    init_weights: Optional[List[np.ndarray]] = None,
    init_biases: Optional[List[np.ndarray]] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    if init_weights is not None and init_biases is not None:
        return [np.asarray(w, dtype=float).copy() for w in init_weights], [
            np.asarray(b, dtype=float).copy() for b in init_biases
        ]

    rng = np.random.default_rng(seed)
    weights: List[np.ndarray] = []
    biases: List[np.ndarray] = []
    act = hidden_activation.lower()

    for i in range(len(layer_sizes) - 1):
        fan_in = layer_sizes[i]
        fan_out = layer_sizes[i + 1]
        if act in {"relu", "leaky_relu"} and i < len(layer_sizes) - 2:
            std = np.sqrt(2.0 / max(fan_in, 1))
            w = rng.normal(0.0, std, size=(fan_in, fan_out))
        else:
            limit = np.sqrt(6.0 / max(fan_in + fan_out, 1))
            w = rng.uniform(-limit, limit, size=(fan_in, fan_out))
        b = np.zeros(fan_out, dtype=float)
        weights.append(w)
        biases.append(b)
    return weights, biases
