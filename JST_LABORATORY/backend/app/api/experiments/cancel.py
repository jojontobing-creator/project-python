"""Experiment cancellation and deletion API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.experiment_repo import ExperimentRepository

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.post("/{experiment_id}/cancel")
def cancel_experiment(experiment_id: int):
    repo = ExperimentRepository()
    exp = repo.get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    repo.update_status(experiment_id, "cancelled")
    return {"id": experiment_id, "status": "cancelled"}


@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: int):
    ExperimentRepository().delete(experiment_id)
    return {"deleted": True}
