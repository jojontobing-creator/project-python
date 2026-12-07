"""Dataset feature and target column assignment API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.dataset_repo import DatasetRepository
from ...schemas.dataset import DatasetColumnsUpdate
from ...services.dataset_service import DatasetService
from ...utils.file_parser import analyze_dataframe

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.patch("/{dataset_id}/columns")
def update_columns(dataset_id: int, payload: DatasetColumnsUpdate):
    repo = DatasetRepository()
    ds = repo.get_by_id(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    df = DatasetService().load_dataframe(dataset_id)
    target = payload.target_column or ds["target_column"]
    analysis = analyze_dataframe(df, target_col=target)
    features = payload.feature_columns if payload.feature_columns is not None else analysis["feature_columns"]
    task_type = payload.task_type or analysis["task_type"]
    repo.update_metadata(
        dataset_id=dataset_id,
        target_column=target,
        feature_columns=features,
        summary=analysis,
        task_type=task_type,
    )
    return {"dataset": repo.get_by_id(dataset_id)}
