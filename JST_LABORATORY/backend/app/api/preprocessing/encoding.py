"""Preprocessing target encoding endpoint."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...preprocessing.cleaner import clean_dataframe
from ...preprocessing.encoder import encode_targets
from ...schemas.preprocessing import EncodingRequest
from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/preprocessing", tags=["preprocessing"])


@router.post("/encode")
def preview_encoding(payload: EncodingRequest):
    ds = DatasetRepository().get_by_id(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(payload.dataset_id)
    cleaned_df, _ = clean_dataframe(df, ds["feature_columns"], ds["target_column"])
    if not ds["target_column"] or ds["target_column"] not in cleaned_df.columns:
        raise HTTPException(status_code=400, detail="Kolom target tidak ditemukan.")
    encoded, info = encode_targets(cleaned_df[ds["target_column"]], task_type=ds["task_type"], scheme=payload.target_encoding)
    return {"encoding": info, "sample_encoded": encoded[:15].tolist()}
