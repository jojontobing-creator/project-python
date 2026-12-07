"""Experiment creation and execution schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ExperimentCreateRequest(BaseModel):
    name: Optional[str] = None
    dataset_id: int
    method_id: str
    params: Dict[str, Any] = Field(default_factory=dict)
    preprocessing: Dict[str, Any] = Field(default_factory=dict)


class ExperimentRunNowRequest(ExperimentCreateRequest):
    auto_execute: bool = True


class PredictRequest(BaseModel):
    experiment_id: int
    inputs: List[List[float]]
