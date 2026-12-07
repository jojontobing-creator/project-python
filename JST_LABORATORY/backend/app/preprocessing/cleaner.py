"""Data cleaning utilities (missing values, duplicates, non-numeric handling, and numeric coercion)."""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def clean_dataframe(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: Optional[str] = None,
    missing_strategy: str = "drop",
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    work = df.copy()
    initial_rows = len(work)
    active_features: List[str] = []
    dropped_columns: List[str] = []
    encoded_columns: List[str] = []

    for col in feature_columns:
        if col not in work.columns:
            continue
        raw_series = work[col].replace(["????", "?", "NA", "null", ""], np.nan)
        non_null = raw_series.dropna()
        if len(non_null) == 0:
            dropped_columns.append(col)
            continue

        numeric_col = pd.to_numeric(raw_series, errors="coerce")
        numeric_ratio = float(numeric_col.notna().sum()) / max(len(non_null), 1)
        if numeric_ratio >= 0.5:
            work[col] = numeric_col
            active_features.append(col)
        else:
            # True non-numeric column: encode low-cardinality category, drop high-cardinality ID column
            n_uniq = int(non_null.nunique())
            if n_uniq <= 25 and col.lower() not in {"id", "no", "no."}:
                work[col] = raw_series.astype("category").cat.codes.replace(-1, np.nan).astype(float)
                encoded_columns.append(col)
                active_features.append(col)
            else:
                dropped_columns.append(col)

    if not active_features:
        raise ValueError("Tidak ada fitur numerik atau kategorikal yang valid pada dataset.")

    if target_column and target_column in work.columns:
        work[target_column] = work[target_column].replace(["????", "?", "NA", "null", ""], np.nan)

    duplicates_removed = 0
    if drop_duplicates:
        before = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(work)

    subset_cols = list(active_features) + ([target_column] if target_column and target_column in work.columns else [])
    missing_before = int(work[subset_cols].isna().sum().sum())

    if missing_strategy == "drop":
        work = work.dropna(subset=subset_cols).reset_index(drop=True)
    else:
        if target_column and target_column in work.columns:
            work = work.dropna(subset=[target_column]).reset_index(drop=True)
        for col in active_features:
            if not pd.api.types.is_numeric_dtype(work[col]):
                continue
            if missing_strategy == "mean":
                fill_val = float(work[col].mean()) if work[col].notna().any() else 0.0
            elif missing_strategy == "median":
                fill_val = float(work[col].median()) if work[col].notna().any() else 0.0
            else:
                fill_val = 0.0
            work[col] = work[col].fillna(fill_val)

    if len(work) == 0:
        raise ValueError("Seluruh baris terhapus saat pembersihan data. Periksa kolom fitur atau strategi missing value.")

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(work),
        "rows_removed": initial_rows - len(work),
        "duplicates_removed": duplicates_removed,
        "missing_detected": missing_before,
        "missing_strategy": missing_strategy,
        "active_features": active_features,
        "encoded_feature_columns": encoded_columns,
        "dropped_columns": dropped_columns,
    }
    return work, report
