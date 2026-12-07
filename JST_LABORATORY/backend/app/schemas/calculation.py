"""Calculation trace schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ManualCalculationRequest(BaseModel):
    method_id: str
    inputs: Optional[List[float]] = None
    target: Optional[float] = None
    target_label: Optional[str] = None
    params: Dict[str, Any] = {}
