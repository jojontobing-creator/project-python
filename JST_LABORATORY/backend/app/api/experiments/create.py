"""Experiment creation and listing API."""
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException

from ...algorithms.registry import get_method_metadata
from ...core.authentication import get_optional_user
from ...database.repositories.dataset_repo import DatasetRepository
from ...database.repositories.experiment_repo import ExperimentRepository
from ...schemas.experiment import ExperimentCreateRequest

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("")
def list_experiments(limit: int = 50):
    return {"experiments": ExperimentRepository().list_all(limit=limit)}


@router.post("/create", status_code=201)
def create_experiment(
    payload: ExperimentCreateRequest,
    user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    ds = DatasetRepository().get_by_id(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    meta = get_method_metadata(payload.method_id)
    merged_params = {**meta.get("default_params", {}), **payload.params}
    exp_id = ExperimentRepository().create(
        name=payload.name or f"{meta['name']} - {ds['name']}",
        dataset_id=ds["id"],
        dataset_name=ds["name"],
        method_id=meta["id"],
        method_name=meta["name"],
        architecture="-",
        params=merged_params,
        preprocessing=payload.preprocessing,
        max_epochs=int(merged_params.get("max_epochs", 100)),
        owner_id=user["id"] if user else None,
    )
    return {"experiment": ExperimentRepository().get_by_id(exp_id)}
