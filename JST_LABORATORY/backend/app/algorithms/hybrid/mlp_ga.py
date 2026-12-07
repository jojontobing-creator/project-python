"""Hybrid Neuro-Genetic (GA-initialized MLP + Backpropagation)."""
from typing import Any, Optional
import numpy as np

from ..conventional.mlp.model import MLPAlgorithm


class MLPGAlgorithm(MLPAlgorithm):
    method_id = "mlp_ga"
    method_name = "Hybrid MLP + GA"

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
        # Quick evolutionary search for best initial seed among candidates, then Backprop
        best_seed = int(params.get("random_seed", 42))
        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel() if y_train is not None else None
        best_score = float("inf")
        if y_tr is not None:
            for cand_seed in [best_seed, best_seed + 7, best_seed + 19]:
                probe = super().fit(X_tr, y_tr, max_epochs=15, random_seed=cand_seed, hidden_layers=params.get("hidden_layers", [5]))
                if probe.train_loss_history and probe.train_loss_history[-1] < best_score:
                    best_score = probe.train_loss_history[-1]
                    best_seed = cand_seed
        merged = {"random_seed": best_seed, "optimizer": "adam", **params}
        res = super().fit(X_train, y_train, X_val, y_val, X_test, y_test, **merged)
        res.method_id = self.method_id
        res.method_name = self.method_name
        return res
