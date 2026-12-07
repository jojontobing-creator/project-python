"""Preprocessing scaling endpoint (train-only fit)."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...preprocessing.pipeline import run_preprocessing_pipeline
from ...schemas.preprocessing import ScalingRequest
from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/preprocessing", tags=["preprocessing"])


@router.post("/scale")
def preview_scaling(payload: ScalingRequest):
    ds = DatasetRepository().get_by_id(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(payload.dataset_id)
    res = run_preprocessing_pipeline(
        df=df,
        feature_columns=ds["feature_columns"],
        target_column=ds["target_column"],
        task_type=ds["task_type"],
        scaler_type=payload.scaler_type,
        train_ratio=payload.train_ratio,
        val_ratio=(1.0 - payload.train_ratio) / 2.0,
        test_ratio=(1.0 - payload.train_ratio) / 2.0,
        random_seed=payload.random_seed,
    )
    return {
        "scaler": res["scaler"],
        "split_sizes": res["split_sizes"],
        "sample_train_scaled": res["X_train"][:10].round(4).tolist(),
        "feature_columns": res["feature_columns"],
    }
