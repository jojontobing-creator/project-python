"""ANFIS-Lite (Adaptive Neuro-Fuzzy Inference via Gaussian membership + Linear Least Squares)."""
from typing import Any, Optional
import numpy as np

from ..conventional.rbfn.model import RBFNAlgorithm


class ANFISLiteAlgorithm(RBFNAlgorithm):
    method_id = "anfis"
    method_name = "ANFIS (Neuro-Fuzzy)"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        **params: Any,
    ):
        merged = {"center_method": "kmeans", "num_centers": 6, "ridge_lambda": 1e-3, **params}
        res = super().fit(X_train, y_train, X_val, y_val, X_test, y_test, **merged)
        res.method_id = self.method_id
        res.method_name = self.method_name
        return res
