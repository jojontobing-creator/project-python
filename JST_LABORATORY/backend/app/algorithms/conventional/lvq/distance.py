"""LVQ Euclidean distance computation: d_j = sqrt(sum((x_i - w_ji)^2))."""
import numpy as np


def compute_prototype_distances(x: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    p_arr = np.asarray(prototypes, dtype=float)
    diff = p_arr - x_arr[np.newaxis, :]
    return np.sqrt(np.sum(diff ** 2, axis=1))
