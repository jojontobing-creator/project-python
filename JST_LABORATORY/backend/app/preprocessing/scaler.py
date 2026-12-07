"""Feature scaling fitted strictly on training split to avoid data leakage."""
from typing import Any, Dict, Optional
import numpy as np


class FeatureScaler:
    def __init__(self, scaler_type: str = "zscore") -> None:
        self.scaler_type = (scaler_type or "none").lower().strip()
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "FeatureScaler":
        X = np.asarray(X_train, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0, ddof=0)
        self.std_ = np.where(self.std_ < 1e-12, 1.0, self.std_)
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if len(arr) == 0 or self.scaler_type == "none":
            return arr
        if self.scaler_type == "zscore":
            return (arr - self.mean_) / self.std_
        if self.scaler_type in {"minmax", "minmax_01"}:
            span = np.where((self.max_ - self.min_) < 1e-12, 1.0, self.max_ - self.min_)
            return (arr - self.min_) / span
        if self.scaler_type == "minmax_11":
            span = np.where((self.max_ - self.min_) < 1e-12, 1.0, self.max_ - self.min_)
            return 2.0 * ((arr - self.min_) / span) - 1.0
        raise ValueError(f"Metode scaling tidak dikenal: {self.scaler_type}")

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scaler_type": self.scaler_type,
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
            "min": self.min_.tolist() if self.min_ is not None else None,
            "max": self.max_.tolist() if self.max_ is not None else None,
        }
