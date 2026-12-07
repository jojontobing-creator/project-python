"""Evaluation and inference service."""
from typing import Any, Dict, List
import numpy as np

from ..algorithms.base.model_state import ModelState
from ..algorithms.registry import get_algorithm_instance
from ..database.repositories.experiment_repo import ExperimentRepository


class EvaluationService:
    def __init__(self) -> None:
        self.exp_repo = ExperimentRepository()

    def get_classification_eval(self, experiment_id: int) -> Dict[str, Any]:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Eksperimen {experiment_id} tidak ditemukan.")
        vis = exp.get("result", {}).get("visualizations", {})
        return {
            "experiment_id": experiment_id,
            "method": exp["method_name"],
            "dataset": exp["dataset_name"],
            "metrics": exp["metrics"],
            "confusion_matrix": vis.get("confusion_matrix"),
        }

    def get_regression_eval(self, experiment_id: int) -> Dict[str, Any]:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Eksperimen {experiment_id} tidak ditemukan.")
        res = exp.get("result", {})
        return {
            "experiment_id": experiment_id,
            "method": exp["method_name"],
            "dataset": exp["dataset_name"],
            "metrics": exp["metrics"],
            "y_true": res.get("y_true", []),
            "y_pred": res.get("y_pred", []),
            "error_distribution": res.get("visualizations", {}).get("activations", {}).get("error_distribution"),
        }

    def predict_new(self, experiment_id: int, inputs: List[List[float]]) -> List[Any]:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp or not exp.get("model_state"):
            raise ValueError("Model eksperimen tidak tersedia untuk prediksi.")
        ms_dict = exp["model_state"]
        state = ModelState(
            method_id=ms_dict["method_id"],
            architecture=ms_dict["architecture"],
            params=ms_dict.get("params", {}),
            weights=ms_dict.get("weights", {}),
            metadata=ms_dict.get("metadata", {}),
        )
        algo = get_algorithm_instance(state.method_id)
        X = np.asarray(inputs, dtype=float)
        scaler_info = exp.get("result", {}).get("preprocessing_summary", {}).get("scaler", {})
        stype = scaler_info.get("scaler_type", "none")
        expected_dim = len(scaler_info.get("mean") or []) or (len(exp.get("result", {}).get("visualizations", {}).get("architecture_graph", {}).get("layers", [{}])[0].get("neurons") or []) if False else None)
        if scaler_info.get("mean") is not None and X.shape[1] != len(scaler_info["mean"]):
            raise ValueError(f"Jumlah fitur input harus {len(scaler_info['mean'])}, tetapi diberikan {X.shape[1]}.")
        if stype == "zscore" and scaler_info.get("mean") is not None:
            X = (X - np.asarray(scaler_info["mean"])) / np.asarray(scaler_info["std"])
        elif stype == "minmax_11" and scaler_info.get("min") is not None:
            span = np.maximum(np.asarray(scaler_info["max"]) - np.asarray(scaler_info["min"]), 1e-12)
            X = 2.0 * ((X - np.asarray(scaler_info["min"])) / span) - 1.0
        elif stype in {"minmax", "minmax_01"} and scaler_info.get("min") is not None:
            span = np.maximum(np.asarray(scaler_info["max"]) - np.asarray(scaler_info["min"]), 1e-12)
            X = (X - np.asarray(scaler_info["min"])) / span
        preds = algo.predict(state, X)
        return preds.tolist()
