"""Abstract base class for all JST algorithms."""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np

from .model_state import ModelState
from .result_schema import TrainingResult


class BaseJSTAlgorithm(ABC):
    method_id: str = "base"
    method_name: str = "Base JST"

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        **params: Any,
    ) -> TrainingResult:
        """Train the model and return structured metrics, traces, and state."""

    @abstractmethod
    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        """Run inference on new samples using a saved ModelState."""
