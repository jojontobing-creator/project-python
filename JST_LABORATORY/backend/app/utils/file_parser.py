"""Robust dataset file parser supporting CSV, TSV/whitespace TXT (e.g. seeds_dataset.txt), and Excel."""
import io
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def parse_dataframe_from_bytes(content: bytes, filename: str) -> pd.DataFrame:
    name = (filename or "").lower()
    if name.endswith((".xls", ".xlsx")):
        df = pd.read_excel(io.BytesIO(content))
        df.columns = [str(c).strip() for c in df.columns]
        return df.replace([np.inf, -np.inf], np.nan)
    if name.endswith(".json"):
        df = pd.read_json(io.BytesIO(content))
        df.columns = [str(c).strip() for c in df.columns]
        return df.replace([np.inf, -np.inf], np.nan)

    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("File dataset kosong.")

    first_line = text.splitlines()[0]
    if "," in first_line:
        df = pd.read_csv(io.StringIO(text), na_values=["????", "?", "NA", "null", ""])
    elif ";" in first_line:
        df = pd.read_csv(io.StringIO(text), sep=";", na_values=["????", "?", "NA", "null", ""])
    else:
        df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, na_values=["????", "?", "NA", "null", ""])
        if all(isinstance(v, str) and not _is_float_str(v) for v in df.iloc[0].tolist()):
            df.columns = [str(c) for c in df.iloc[0].tolist()]
            df = df.iloc[1:].reset_index(drop=True)
        else:
            n_cols = df.shape[1]
            df.columns = [f"x{i+1}" for i in range(n_cols - 1)] + ["target"] if n_cols > 1 else ["x1"]

    df.columns = [str(c).strip() for c in df.columns]
    return df.replace([np.inf, -np.inf], np.nan)


def parse_dataframe_from_path(file_path: Path) -> pd.DataFrame:
    return parse_dataframe_from_bytes(file_path.read_bytes(), file_path.name)


def _is_float_str(val: Any) -> bool:
    try:
        float(str(val).strip())
        return True
    except ValueError:
        return False


def _safe_stat(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return round(f, 6) if np.isfinite(f) else None
    except Exception:
        return None


def analyze_dataframe(df: pd.DataFrame, target_col: Optional[str] = None) -> Dict[str, Any]:
    cols_info: List[Dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        dtype = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        unique_cnt = int(series.nunique(dropna=True))
        info: Dict[str, Any] = {
            "name": str(col),
            "dtype": dtype,
            "missing": missing,
            "unique": unique_cnt,
        }
        non_na = series.dropna()
        if dtype == "numeric" and len(non_na) > 0:
            info["min"] = _safe_stat(non_na.min())
            info["max"] = _safe_stat(non_na.max())
            info["mean"] = _safe_stat(non_na.mean())
            info["std"] = _safe_stat(non_na.std(ddof=0))
        else:
            info["sample_values"] = [str(v) for v in non_na.unique()[:5].tolist()]
        cols_info.append(info)

    detected_target = target_col if target_col in df.columns else str(df.columns[-1])
    target_series = df[detected_target].dropna()
    n_unique = int(target_series.nunique())
    if not pd.api.types.is_numeric_dtype(target_series) or n_unique <= 10:
        task_type = "classification"
    else:
        task_type = "regression"

    return {
        "row_count": int(df.shape[0]),
        "col_count": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "target_column": detected_target,
        "feature_columns": [str(c) for c in df.columns if str(c) != detected_target],
        "task_type": task_type,
        "columns": cols_info,
    }
