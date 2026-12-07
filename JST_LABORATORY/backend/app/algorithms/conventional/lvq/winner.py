"""LVQ winner prototype selection (minimum Euclidean distance)."""
from typing import Tuple
import numpy as np


def select_winner(distances: np.ndarray) -> Tuple[int, float]:
    winner_idx = int(np.argmin(distances))
    return winner_idx, float(distances[winner_idx])
