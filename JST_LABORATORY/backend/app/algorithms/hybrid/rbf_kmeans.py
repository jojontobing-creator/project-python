"""Hybrid RBFN + K-Means Ridge variant."""
from typing import Any, Optional
import numpy as np

from ..conventional.rbfn.model import RBFNAlgorithm


class RBFKMeansHybridAlgorithm(RBFNAlgorithm):
    method_id = "rbf_kmeans"
    method_name = "Hybrid RBFN + K-Means"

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
        merged = {"center_method": "kmeans", "ridge_lambda": 0.01, "num_centers": 10, **params}
        res = super().fit(X_train, y_train, X_val, y_val, X_test, y_test, **merged)
        res.method_id = self.method_id
        res.method_name = self.method_name
        return res
