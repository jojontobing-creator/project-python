"""Network weights and delta-W inspection API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.experiment_repo import ExperimentRepository

router = APIRouter(prefix="/api/calculations", tags=["calculations"])


@router.get("/experiment/{experiment_id}/weights")
def get_experiment_weights(experiment_id: int):
    exp = ExperimentRepository().get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    traces = ExperimentRepository().get_traces(experiment_id)
    latest_table = traces[-1].get("weight_table", []) if traces else []
    delta_series = exp.get("result", {}).get("visualizations", {}).get("weight_delta", {})
    return {
        "experiment_id": experiment_id,
        "architecture": exp["architecture"],
        "weight_table": latest_table,
        "weight_delta": delta_series,
        "raw_weights": exp.get("model_state", {}).get("weights", {}),
    }
