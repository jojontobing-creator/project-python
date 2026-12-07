"""Gradient calculation helpers for Backpropagation and Adaline."""
from typing import Tuple
import numpy as np

from .activation_engine import derivative_from_output


def compute_output_delta(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    z_out: np.ndarray,
    activation: str = "sigmoid",
    loss_type: str = "mse",
) -> np.ndarray:
    """
    Compute output layer delta dL/dz_out.
    For MSE L = 0.5 * (t - y)^2: delta = (y - t) * f'(z_out).
    For cross_entropy with softmax/sigmoid: delta = (y - t).
    """
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    if loss_type in {"bce", "cross_entropy"} and activation in {"sigmoid", "softmax"}:
        return err
    deriv = derivative_from_output(np.asarray(y_pred, dtype=float), np.asarray(z_out, dtype=float), activation)
    return err * deriv


def compute_hidden_delta(
    next_delta: np.ndarray,
    next_weights: np.ndarray,
    a_hidden: np.ndarray,
    z_hidden: np.ndarray,
    activation: str = "sigmoid",
) -> np.ndarray:
    """
    Compute hidden layer delta: delta_h = (delta_next @ W_next.T) * f'(z_h).
    Uses OLD weights before parameter update, per backpropagation rule.
    """
    propagated = np.asarray(next_delta, dtype=float) @ np.asarray(next_weights, dtype=float).T
    deriv = derivative_from_output(np.asarray(a_hidden, dtype=float), np.asarray(z_hidden, dtype=float), activation)
    return propagated * deriv


def compute_layer_gradients(
    a_prev: np.ndarray,
    delta: np.ndarray,
    l2_lambda: float = 0.0,
    weights: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dL/dW and dL/db averaged over batch (or single sample if 1D)."""
    A = np.atleast_2d(np.asarray(a_prev, dtype=float))
    D = np.atleast_2d(np.asarray(delta, dtype=float))
    n = max(A.shape[0], 1)
    grad_w = (A.T @ D) / n
    if l2_lambda > 0.0 and weights is not None:
        grad_w = grad_w + (l2_lambda / n) * np.asarray(weights, dtype=float)
    grad_b = np.sum(D, axis=0) / n
    return grad_w, grad_b
