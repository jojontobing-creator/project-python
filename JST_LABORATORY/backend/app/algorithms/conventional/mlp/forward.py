"""MLP forward propagation across arbitrary layers."""
from typing import Dict, List
import numpy as np

from ....calculation_engine.activation_engine import activate


def mlp_forward(
    X: np.ndarray,
    weights: List[np.ndarray],
    biases: List[np.ndarray],
    hidden_activation: str = "sigmoid",
    output_activation: str = "sigmoid",
) -> Dict[str, List[np.ndarray]]:
    a_curr = np.atleast_2d(np.asarray(X, dtype=float))
    activations: List[np.ndarray] = [a_curr]
    nets: List[np.ndarray] = []

    n_layers = len(weights)
    for l_idx in range(n_layers):
        z = a_curr @ weights[l_idx] + biases[l_idx]
        act_name = output_activation if l_idx == n_layers - 1 else hidden_activation
        a_next = activate(z, name=act_name)
        nets.append(z)
        activations.append(a_next)
        a_curr = a_next

    return {"nets": nets, "activations": activations}
