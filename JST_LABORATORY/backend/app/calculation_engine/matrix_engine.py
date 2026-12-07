"""Matrix operations for MLP batch processing and RBFN design matrix / Ridge least squares."""
import numpy as np


def design_matrix_gaussian(X: np.ndarray, centers: np.ndarray, sigmas: np.ndarray, add_bias: bool = True) -> np.ndarray:
    """Compute Phi where Phi[i, j] = exp(-||x_i - c_j||^2 / (2 * sigma_j^2))."""
    X_arr = np.asarray(X, dtype=float)
    C_arr = np.asarray(centers, dtype=float)
    S_arr = np.maximum(np.asarray(sigmas, dtype=float), 1e-8)

    # Squared Euclidean distance (N, K)
    diff = X_arr[:, np.newaxis, :] - C_arr[np.newaxis, :, :]
    sq_dist = np.sum(diff ** 2, axis=2)
    phi = np.exp(-sq_dist / (2.0 * (S_arr[np.newaxis, :] ** 2)))
    if add_bias:
        phi = np.hstack([phi, np.ones((phi.shape[0], 1), dtype=float)])
    return phi


def solve_ridge_least_squares(Phi: np.ndarray, targets: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """Solve beta = (Phi^T Phi + lam * I)^-1 Phi^T t cleanly using solve/lstsq."""
    Phi_arr = np.asarray(Phi, dtype=float)
    T_arr = np.asarray(targets, dtype=float)
    if lam > 0.0:
        n_cols = Phi_arr.shape[1]
        reg = lam * np.eye(n_cols, dtype=float)
        # Do not regularize bias column (last column) strongly if >1 col
        if n_cols > 1:
            reg[-1, -1] = 1e-10
        lhs = Phi_arr.T @ Phi_arr + reg
        rhs = Phi_arr.T @ T_arr
        return np.linalg.solve(lhs, rhs)
    beta, _, _, _ = np.linalg.lstsq(Phi_arr, T_arr, rcond=None)
    return beta


def pairwise_euclidean(X: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    diff = X[:, np.newaxis, :] - prototypes[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))
