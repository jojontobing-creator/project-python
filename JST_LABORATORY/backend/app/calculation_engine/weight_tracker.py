"""Weight change tracker across epochs for Delta-W visualization and weight inspection."""
from typing import Dict, List
import numpy as np


class WeightTracker:
    def __init__(self) -> None:
        self.delta_history: List[float] = []
        self.epoch_weight_snapshots: List[Dict[str, List]] = []

    def record_delta(self, old_params: List[np.ndarray], new_params: List[np.ndarray]) -> float:
        total_sq = 0.0
        total_count = 0
        signed_sum = 0.0
        for old_p, new_p in zip(old_params, new_params):
            diff = np.asarray(new_p, dtype=float) - np.asarray(old_p, dtype=float)
            total_sq += float(np.sum(diff ** 2))
            signed_sum += float(np.sum(diff))
            total_count += diff.size
        rms_signed = (signed_sum / max(total_count, 1)) if total_count else 0.0
        # Keep signed or norm delta cleanly rounded
        val = round(rms_signed if abs(rms_signed) > 1e-9 else float(np.sqrt(total_sq / max(total_count, 1))), 6)
        self.delta_history.append(val)
        return val
