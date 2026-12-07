"""End-to-end leak-free preprocessing pipeline."""
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .cleaner import clean_dataframe
from .encoder import encode_targets
from .scaler import FeatureScaler
from .splitter import split_dataset


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: Optional[str],
    task_type: str = "classification",
    missing_strategy: str = "drop",
    drop_duplicates: bool = True,
    target_encoding: str = "label",
    scaler_type: str = "zscore",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = True,
    random_seed: int = 42,
) -> Dict[str, Any]:
    cleaned_df, clean_report = clean_dataframe(
        df,
        feature_columns=feature_columns,
        target_column=target_column,
        missing_strategy=missing_strategy,
        drop_duplicates=drop_duplicates,
    )

    valid_features = [c for c in clean_report.get("active_features", feature_columns) if c in cleaned_df.columns]
    X_raw = cleaned_df[valid_features].to_numpy(dtype=float)

    if target_column and target_column in cleaned_df.columns:
        y_enc, enc_info = encode_targets(cleaned_df[target_column], task_type=task_type, scheme=target_encoding)
    else:
        y_enc = None
        enc_info = {"scheme": "none", "classes": [], "num_classes": 0, "mapping": {}}

    splits = split_dataset(
        X_raw,
        y_enc,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        stratify=stratify and task_type == "classification",
        random_seed=random_seed,
    )

    scaler = FeatureScaler(scaler_type=scaler_type)
    X_train_scaled = scaler.fit_transform(splits["X_train"])
    X_val_scaled = scaler.transform(splits["X_val"])
    X_test_scaled = scaler.transform(splits["X_test"])

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": splits["y_train"],
        "y_val": splits["y_val"],
        "y_test": splits["y_test"],
        "feature_columns": valid_features,
        "clean_report": clean_report,
        "encoding": enc_info,
        "scaler": scaler.to_dict(),
        "split_sizes": {
            "train": int(len(X_train_scaled)),
            "val": int(len(X_val_scaled)),
            "test": int(len(X_test_scaled)),
        },
    }
