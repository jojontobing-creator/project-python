"""Dataset quality validation API (missing values, duplicates, class balance)."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...services.dataset_service import DatasetService
from ...utils.file_parser import analyze_dataframe

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/{dataset_id}/validate")
def validate_dataset(dataset_id: int):
    ds = DatasetRepository().get_by_id(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(dataset_id)
    analysis = analyze_dataframe(df, target_col=ds["target_column"])
    warnings = []
    if analysis["total_missing"] > 0:
        warnings.append(f"Ditemukan {analysis['total_missing']} nilai kosong (NaN/????) yang perlu ditangani di Preprocessing.")
    if analysis["duplicate_rows"] > 0:
        warnings.append(f"Ditemukan {analysis['duplicate_rows']} baris duplikat.")
    non_num_feats = [c["name"] for c in analysis.get("columns", []) if c["name"] in ds["feature_columns"] and c["dtype"] != "numeric"]
    if non_num_feats:
        warnings.append(f"Kolom fitur non-numerik terdeteksi ({', '.join(non_num_feats)}): kolom kategori akan di-encode dan kolom ID akan diabaikan otomatis saat pelatihan.")
    class_balance = {}
    if ds["target_column"] in df.columns and analysis["task_type"] == "classification":
        vc = df[ds["target_column"]].dropna().astype(str).value_counts().to_dict()
        class_balance = {str(k): int(v) for k, v in vc.items()}
    return {
        "valid": len(warnings) == 0,
        "warnings": warnings,
        "analysis": analysis,
        "class_balance": class_balance,
    }
