"""Formulas reference API."""
from fastapi import APIRouter

from ...calculation_engine.formula_registry import get_formula_spec, list_all_formulas

router = APIRouter(prefix="/api/calculations", tags=["calculations"])


@router.get("/formulas")
def get_all_formulas():
    return {"formulas": list_all_formulas()}


@router.get("/formulas/{method_id}")
def get_method_formulas(method_id: str):
    return {"formula_spec": get_formula_spec(method_id)}
