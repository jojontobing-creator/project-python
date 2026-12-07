"""Dataset upload and list API."""
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ...core.authentication import get_optional_user
from ...database.repositories.dataset_repo import DatasetRepository
from ...services.dataset_service import DatasetService

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("")
def list_datasets():
    return {"datasets": DatasetRepository().list_all()}


@router.post("/upload", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    target_column: Optional[str] = Form(None),
    user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File kosong.")
    try:
        ds = DatasetService().upload_dataset(
            content=content,
            filename=file.filename or "dataset.csv",
            name=name,
            target_col=target_column or None,
            owner_id=user["id"] if user else None,
        )
        return {"dataset": ds}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: int):
    DatasetRepository().delete(dataset_id)
    return {"deleted": True}
