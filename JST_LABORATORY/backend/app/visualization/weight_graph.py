"""Weight delta (ΔW) series data builder."""
from typing import Any, Dict, List


def build_weight_delta_series(deltas: List[float]) -> Dict[str, Any]:
    return {
        "epochs": list(range(1, len(deltas) + 1)),
        "delta_w": deltas,
    }
