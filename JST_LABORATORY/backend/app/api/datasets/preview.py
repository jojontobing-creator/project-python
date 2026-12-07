"""Dataset preview API."""
from fastapi import APIRouter, HTTPException, Query

from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/{dataset_id}/preview")
def preview_dataset(dataset_id: int, limit: int = Query(default=25, ge=1, le=200)):
    try:
        return DatasetService().preview(dataset_id, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
