"""Experiment execution and prediction API."""
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException

from ...core.authentication import get_optional_user
from ...schemas.experiment import ExperimentRunNowRequest, PredictRequest
from ...services.evaluation_service import EvaluationService
from ...services.training_service import TrainingService

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.post("/run")
def run_experiment_now(
    payload: ExperimentRunNowRequest,
    user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    try:
        exp = TrainingService().create_and_run(
            dataset_id=payload.dataset_id,
            method_id=payload.method_id,
            name=payload.name,
            params=payload.params,
            preprocessing=payload.preprocessing,
            owner_id=user["id"] if user else None,
        )
        return {"experiment": exp}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/{experiment_id}/execute")
def execute_existing(
    experiment_id: int,
    user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    try:
        exp = TrainingService().execute_experiment(
            experiment_id,
            owner_id=user["id"] if user else None,
        )
        return {"experiment": exp}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/predict")
def predict_sample(payload: PredictRequest):
    try:
        preds = EvaluationService().predict_new(payload.experiment_id, payload.inputs)
        return {"predictions": preds}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
