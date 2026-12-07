"""Algorithm parameters & formula specification API."""
from fastapi import APIRouter

from ...algorithms.registry import get_method_metadata
from ...calculation_engine.formula_registry import get_formula_spec

router = APIRouter(prefix="/api/algorithms", tags=["algorithms"])


@router.get("/{method_id}/parameters")
def get_parameters(method_id: str):
    meta = get_method_metadata(method_id)
    formulas = get_formula_spec(method_id)
    return {"method": meta, "formula_spec": formulas}
