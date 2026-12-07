"""MLP loss functions (half-MSE matching guide, MSE, BCE/CE)."""
import numpy as np


def compute_mlp_loss(y_true: np.ndarray, y_pred: np.ndarray, loss_type: str = "mse") -> float:
    yt = np.atleast_2d(np.asarray(y_true, dtype=float))
    yp = np.atleast_2d(np.asarray(y_pred, dtype=float))
    if loss_type == "bce":
        eps = 1e-12
        yp_c = np.clip(yp, eps, 1.0 - eps)
        return float(-np.mean(yt * np.log(yp_c) + (1.0 - yt) * np.log(1.0 - yp_c)))
    if loss_type == "cross_entropy":
        eps = 1e-12
        yp_c = np.clip(yp, eps, 1.0)
        return float(-np.mean(np.sum(yt * np.log(yp_c), axis=1)))
    # Guide standard: L = 1/2 * (t - y_hat)^2 averaged over samples
    return float(0.5 * np.mean(np.sum((yt - yp) ** 2, axis=1)))
