"""Confusion matrix visualization payload."""
from typing import Any, Dict, Optional


def format_confusion_matrix(cm_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not cm_data:
        return {"labels": [], "matrix": [], "max_value": 0}
    mat = cm_data.get("matrix", [])
    max_v = max((max(row) for row in mat if row), default=0)
    return {
        "labels": cm_data.get("labels", []),
        "matrix": mat,
        "max_value": max_v,
    }
