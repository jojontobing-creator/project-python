"""Preprocessing train/val/test splitting endpoint."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...preprocessing.pipeline import run_preprocessing_pipeline
from ...schemas.preprocessing import SplittingRequest
from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/preprocessing", tags=["preprocessing"])


@router.post("/split")
def preview_split(payload: SplittingRequest):
    ds = DatasetRepository().get_by_id(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(payload.dataset_id)
    res = run_preprocessing_pipeline(
        df=df,
        feature_columns=ds["feature_columns"],
        target_column=ds["target_column"],
        task_type=ds["task_type"],
        train_ratio=payload.train_ratio,
        val_ratio=payload.val_ratio,
        test_ratio=payload.test_ratio,
        stratify=payload.stratify,
        random_seed=payload.random_seed,
    )
    return {
        "split_sizes": res["split_sizes"],
        "clean_report": res["clean_report"],
        "encoding": res["encoding"],
        "note": "Normalisasi hanya dipelajari dari data latih (mencegah data leakage).",
    }
