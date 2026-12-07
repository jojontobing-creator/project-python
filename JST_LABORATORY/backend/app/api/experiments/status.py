"""Experiment detail and status API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.experiment_repo import ExperimentRepository

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("/{experiment_id}")
def get_experiment_detail(experiment_id: int):
    exp = ExperimentRepository().get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    return {"experiment": exp}


@router.get("/{experiment_id}/status")
def get_experiment_status(experiment_id: int):
    exp = ExperimentRepository().get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    return {
        "id": exp["id"],
        "status": exp["status"],
        "epochs_run": exp["epochs_run"],
        "max_epochs": exp["max_epochs"],
        "accuracy": exp["accuracy"],
        "loss": exp["loss"],
    }
