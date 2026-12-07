"""RBFN output weight estimation via Least Squares / Ridge or iterative Delta rule."""
from typing import Tuple
import numpy as np

from ....calculation_engine.matrix_engine import solve_ridge_least_squares


def estimate_output_weights(Phi: np.ndarray, Y: np.ndarray, ridge_lambda: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Solve for beta and bias (last row of beta when Phi has bias column)."""
    Y_2d = np.asarray(Y, dtype=float)
    if Y_2d.ndim == 1:
        Y_2d = Y_2d.reshape(-1, 1)
    solved = solve_ridge_least_squares(Phi, Y_2d, lam=ridge_lambda)
    beta = solved[:-1, :]
    bias = solved[-1, :]
    return beta, bias
