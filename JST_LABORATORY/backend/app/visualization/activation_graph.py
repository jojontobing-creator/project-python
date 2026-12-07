"""Activation distribution, error distribution histogram, and neuron activation trajectories."""
from typing import Any, Dict, List
import numpy as np


def build_histogram(values: List[float], bins: int = 16) -> Dict[str, Any]:
    if not values:
        return {"labels": [], "counts": [], "edges": []}
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"labels": [], "counts": [], "edges": []}
    counts, edges = np.histogram(arr, bins=min(bins, max(4, len(arr))))
    labels = [f"{edges[i]:.2f}" for i in range(len(counts))]
    return {
        "labels": labels,
        "counts": counts.tolist(),
        "edges": [round(float(e), 4) for e in edges],
    }


def build_activation_charts(
    neuron_history: Dict[str, List[float]],
    activation_samples: List[float],
    residuals: List[float],
) -> Dict[str, Any]:
    max_len = max((len(v) for v in neuron_history.values()), default=0)
    return {
        "neuron_trajectories": {
            "epochs": list(range(1, max_len + 1)),
            "series": neuron_history,
        },
        "activation_distribution": build_histogram(activation_samples, bins=18),
        "error_distribution": build_histogram(residuals, bins=18),
    }
