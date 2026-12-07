"""Neuron graph and per-neuron activation trajectory API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.experiment_repo import ExperimentRepository

router = APIRouter(prefix="/api/calculations", tags=["calculations"])


@router.get("/experiment/{experiment_id}/neurons")
def get_experiment_neurons(experiment_id: int):
    exp = ExperimentRepository().get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    vis = exp.get("result", {}).get("visualizations", {})
    return {
        "experiment_id": experiment_id,
        "architecture_graph": vis.get("architecture_graph"),
        "activations": vis.get("activations"),
    }
