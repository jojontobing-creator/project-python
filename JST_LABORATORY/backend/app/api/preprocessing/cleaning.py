"""Preprocessing cleaning endpoint."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...preprocessing.cleaner import clean_dataframe
from ...schemas.preprocessing import CleaningRequest
from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/preprocessing", tags=["preprocessing"])


@router.post("/clean")
def preview_cleaning(payload: CleaningRequest):
    ds = DatasetRepository().get_by_id(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(payload.dataset_id)
    cleaned_df, report = clean_dataframe(
        df,
        feature_columns=ds["feature_columns"],
        target_column=ds["target_column"],
        missing_strategy=payload.missing_strategy,
        drop_duplicates=payload.drop_duplicates,
    )
    return {
        "report": report,
        "preview": cleaned_df.head(15).fillna("").to_dict(orient="records"),
    }
