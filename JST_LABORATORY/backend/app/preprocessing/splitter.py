"""Train / Validation / Test splitting with optional stratification."""
from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.model_selection import train_test_split


def split_dataset(
    X: np.ndarray,
    y: Optional[np.ndarray],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = True,
    random_seed: int = 42,
) -> Dict[str, np.ndarray]:
    n = len(X)
    if n < 6:
        # Very small illustrative datasets (like 4-row AND/OR/Panduan table): train on all, mirror test
        return {
            "X_train": X.copy(),
            "X_val": X.copy(),
            "X_test": X.copy(),
            "y_train": y.copy() if y is not None else None,
            "y_val": y.copy() if y is not None else None,
            "y_test": y.copy() if y is not None else None,
        }

    total = train_ratio + val_ratio + test_ratio
    tr = train_ratio / total
    va = val_ratio / total
    te = test_ratio / total

    strat_y = y if (stratify and y is not None and _can_stratify(y)) else None
    hold_ratio = max(va + te, 0.05)

    if y is not None:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=hold_ratio, random_state=random_seed, stratify=strat_y
        )
        if va > 0 and len(X_temp) >= 4:
            rel_test = te / (va + te)
            strat_temp = y_temp if (stratify and _can_stratify(y_temp)) else None
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=rel_test, random_state=random_seed, stratify=strat_temp
            )
        else:
            X_val, y_val = X_temp.copy(), y_temp.copy()
            X_test, y_test = X_temp.copy(), y_temp.copy()
    else:
        X_train, X_temp = train_test_split(X, test_size=hold_ratio, random_state=random_seed)
        if va > 0 and len(X_temp) >= 4:
            rel_test = te / (va + te)
            X_val, X_test = train_test_split(X_temp, test_size=rel_test, random_state=random_seed)
        else:
            X_val, X_test = X_temp.copy(), X_temp.copy()
        y_train = y_val = y_test = None

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def _can_stratify(y: np.ndarray) -> bool:
    if y.ndim > 1:
        return False
    _, counts = np.unique(y, return_counts=True)
    return len(counts) >= 2 and int(np.min(counts)) >= 2
