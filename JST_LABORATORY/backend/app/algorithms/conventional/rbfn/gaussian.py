"""RBFN Gaussian basis activations and width (sigma) estimation."""
from typing import Optional, Tuple
import numpy as np

from ....calculation_engine.matrix_engine import design_matrix_gaussian


def compute_sigmas(centers: np.ndarray, manual_sigma: Optional[float] = None) -> np.ndarray:
    k = len(centers)
    if manual_sigma is not None and float(manual_sigma) > 0:
        return np.full(k, float(manual_sigma), dtype=float)
    if k <= 1:
        return np.ones(k, dtype=float)
    diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    d_max = float(np.max(dists))
    # Standard RBF heuristic: sigma = d_max / sqrt(2 * K)
    sigma = d_max / np.sqrt(2.0 * k) if d_max > 1e-8 else 1.0
    return np.full(k, max(sigma, 1e-4), dtype=float)


def rbf_activations(X: np.ndarray, centers: np.ndarray, sigmas: np.ndarray, add_bias: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Phi_with_optional_bias, sq_distances)."""
    X_arr = np.atleast_2d(np.asarray(X, dtype=float))
    C_arr = np.asarray(centers, dtype=float)
    diff = X_arr[:, np.newaxis, :] - C_arr[np.newaxis, :, :]
    sq_dists = np.sum(diff ** 2, axis=2)
    phi = design_matrix_gaussian(X_arr, C_arr, sigmas, add_bias=add_bias)
    return phi, sq_dists
