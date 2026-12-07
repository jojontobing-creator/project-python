"""Classification evaluation and multi-experiment comparison API."""
from fastapi import APIRouter, HTTPException

from ...schemas.evaluation import EvaluationCompareRequest
from ...services.comparison_service import ComparisonService
from ...services.evaluation_service import EvaluationService

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/classification/{experiment_id}")
def get_classification_evaluation(experiment_id: int):
    try:
        return EvaluationService().get_classification_eval(experiment_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/compare")
def compare_experiments(payload: EvaluationCompareRequest):
    return ComparisonService().compare_experiments(payload.experiment_ids)
