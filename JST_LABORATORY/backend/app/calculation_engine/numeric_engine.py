"""Scalar and vector numeric operations with overflow guards."""
import numpy as np


def weighted_sum(x: np.ndarray, w: np.ndarray, b: float = 0.0) -> float:
    return float(np.dot(np.asarray(x, dtype=float), np.asarray(w, dtype=float)) + float(b))


def squared_euclidean_distance(x: np.ndarray, c: np.ndarray) -> float:
    diff = np.asarray(x, dtype=float) - np.asarray(c, dtype=float)
    return float(np.sum(diff ** 2))


def euclidean_distance(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(squared_euclidean_distance(x, w)))


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(diff ** 2))


def half_squared_error(target: float, pred: float) -> float:
    diff = float(np.clip(float(target) - float(pred), -1e100, 1e100))
    return 0.5 * (diff * diff)
