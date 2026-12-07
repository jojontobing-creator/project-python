"""Evaluation schemas."""
from typing import List, Optional
from pydantic import BaseModel


class EvaluationCompareRequest(BaseModel):
    experiment_ids: List[int]
