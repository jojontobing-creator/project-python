"""Clustering evaluation API."""
from fastapi import APIRouter, HTTPException

from ...database.repositories.experiment_repo import ExperimentRepository

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/clustering/{experiment_id}")
def get_clustering_evaluation(experiment_id: int):
    exp = ExperimentRepository().get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    res = exp.get("result", {})
    return {
        "experiment_id": experiment_id,
        "method": exp["method_name"],
        "dataset": exp["dataset_name"],
        "metrics": exp["metrics"],
        "cluster_assignments": res.get("y_pred", []),
    }
