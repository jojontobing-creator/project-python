"""Unit tests for preprocessing leak-freedom and running all 19 catalog methods."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.algorithms.registry import METHOD_CATALOG, get_algorithm_instance
from backend.app.preprocessing.pipeline import run_preprocessing_pipeline


def test_preprocessing_prevents_data_leakage():
    df = pd.DataFrame({
        "f1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 5000.0, 6000.0],
        "f2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        "target": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    })
    out = run_preprocessing_pipeline(
        df=df,
        feature_columns=["f1", "f2"],
        target_column="target",
        task_type="classification",
        scaler_type="zscore",
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
    )
    # Train mean/std must match X_train ONLY, not full df
    assert np.allclose(np.mean(out["X_train"], axis=0), [0.0, 0.0], atol=1e-6)
    assert out["split_sizes"]["train"] + out["split_sizes"]["val"] + out["split_sizes"]["test"] == len(df)


def test_all_19_catalog_methods_run_cleanly():
    assert len(METHOD_CATALOG) == 19
    iris = load_iris()
    X = iris.data
    y = iris.target
    # Split simple deterministic subset
    X_tr, X_val, X_te = X[:100], X[100:125], X[125:]
    y_tr, y_val, y_te = y[:100], y[100:125], y[125:]

    for entry in METHOD_CATALOG:
        algo = get_algorithm_instance(entry["id"])
        task = entry["tasks"][0]
        params = dict(entry["default_params"])
        params["max_epochs"] = min(int(params.get("max_epochs", 20)), 20)
        params["task_type"] = task
        res = algo.fit(X_tr, y_tr if task != "clustering" else None, X_val, y_val, X_te, y_te, **params)
        assert res.method_id == entry["id"]
        assert res.architecture
        assert len(res.traces) >= 1
        assert res.model_state is not None
        preds = algo.predict(res.model_state, X_te[:5])
        assert len(preds) == 5


def test_clean_dataframe_handles_mixed_string_id_and_categorical_columns():
    from backend.app.preprocessing.cleaner import clean_dataframe

    df = pd.DataFrame({
        "No.": [1, 2, 3, 4, 5, 6, 7, 8],
        "Id": ["ID_01", "ID_02", "ID_03", "ID_04", "ID_05", "ID_06", "ID_07", "ID_08"],
        "wheatvariety": ["Kama", "Kama", "Rosa", "Rosa", "Canadian", "Canadian", "Kama", "Rosa"],
        "f1": [15.1, 14.8, 18.2, 18.5, 11.4, 11.9, 15.0, 18.1],
        "germlength": [5.1, 4.9, 6.2, 6.4, 4.3, 4.5, 5.0, 6.1],
    })
    cleaned, report = clean_dataframe(
        df,
        feature_columns=["No.", "Id", "wheatvariety", "f1"],
        target_column="germlength",
    )
    assert len(cleaned) == 8
    assert "Id" in report["dropped_columns"]
    assert "wheatvariety" in report["encoded_feature_columns"]
    assert "f1" in report["active_features"]

