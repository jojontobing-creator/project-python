"""Deep MLP (multi-hidden-layer ReLU + Adam) built on the core MLP engine."""
from typing import Any, Optional
import numpy as np

from ..conventional.mlp.model import MLPAlgorithm


class DeepMLPAlgorithm(MLPAlgorithm):
    method_id = "deep_mlp"
    method_name = "Deep MLP (ReLU + Adam)"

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
        merged = {
            "hidden_layers": [8, 6],
            "hidden_activation": "relu",
            "optimizer": "adam",
            "learning_rate": 0.02,
            "max_epochs": 200,
            **params,
        }
        res = super().fit(X_train, y_train, X_val, y_val, X_test, y_test, **merged)
        res.method_id = self.method_id
        res.method_name = self.method_name
        return res
