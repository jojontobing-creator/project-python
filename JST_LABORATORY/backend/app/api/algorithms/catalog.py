"""Algorithms catalog API."""
from fastapi import APIRouter

from ...algorithms.registry import METHOD_CATALOG

router = APIRouter(prefix="/api/algorithms", tags=["algorithms"])


@router.get("/catalog")
def get_catalog():
    return {"total": len(METHOD_CATALOG), "methods": METHOD_CATALOG}
