"""Regression evaluation API."""
from fastapi import APIRouter, HTTPException

from ...services.evaluation_service import EvaluationService

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/regression/{experiment_id}")
def get_regression_evaluation(experiment_id: int):
    try:
        return EvaluationService().get_regression_eval(experiment_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
