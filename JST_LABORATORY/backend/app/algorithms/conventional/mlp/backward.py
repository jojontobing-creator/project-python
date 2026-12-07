"""MLP backpropagation using exact chain rule."""
from typing import Dict, List
import numpy as np

from ....calculation_engine.gradient_engine import (
    compute_hidden_delta,
    compute_layer_gradients,
    compute_output_delta,
)


def mlp_backward(
    y_true: np.ndarray,
    cache: Dict[str, List[np.ndarray]],
    weights: List[np.ndarray],
    hidden_activation: str = "sigmoid",
    output_activation: str = "sigmoid",
    loss_type: str = "mse",
    l2_lambda: float = 0.0,
) -> Dict[str, List[np.ndarray]]:
    nets = cache["nets"]
    activations = cache["activations"]
    n_layers = len(weights)

    deltas: List[np.ndarray] = [None] * n_layers  # type: ignore
    grad_w: List[np.ndarray] = [None] * n_layers  # type: ignore
    grad_b: List[np.ndarray] = [None] * n_layers  # type: ignore

    # Output layer delta
    y_pred = activations[-1]
    z_out = nets[-1]
    deltas[-1] = compute_output_delta(
        y_pred=y_pred,
        y_true=np.atleast_2d(y_true),
        z_out=z_out,
        activation=output_activation,
        loss_type=loss_type,
    )

    # Hidden layers backward (using old weights)
    for l_idx in range(n_layers - 2, -1, -1):
        deltas[l_idx] = compute_hidden_delta(
            next_delta=deltas[l_idx + 1],
            next_weights=weights[l_idx + 1],
            a_hidden=activations[l_idx + 1],
            z_hidden=nets[l_idx],
            activation=hidden_activation,
        )

    for l_idx in range(n_layers):
        gw, gb = compute_layer_gradients(
            a_prev=activations[l_idx],
            delta=deltas[l_idx],
            l2_lambda=l2_lambda,
            weights=weights[l_idx],
        )
        grad_w[l_idx] = gw
        grad_b[l_idx] = gb

    return {"deltas": deltas, "grad_w": grad_w, "grad_b": grad_b}
