"""RBFN center selection (K-Means or sample-based)."""
from typing import Optional
import numpy as np
from sklearn.cluster import KMeans


def select_centers(
    X_train: np.ndarray,
    num_centers: int = 5,
    method: str = "kmeans",
    seed: int = 42,
    explicit_centers: Optional[np.ndarray] = None,
) -> np.ndarray:
    if explicit_centers is not None:
        return np.asarray(explicit_centers, dtype=float)
    X = np.asarray(X_train, dtype=float)
    k = min(max(1, int(num_centers)), len(X))
    if method == "samples" or len(X) <= k:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=k, replace=False)
        return X[idx].copy()
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    km.fit(X)
    return km.cluster_centers_
