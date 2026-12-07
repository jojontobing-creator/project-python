"""Admin system summary and logs API."""
from fastapi import APIRouter

from ...algorithms.registry import METHOD_CATALOG
from ...database.repositories.dataset_repo import DatasetRepository
from ...database.repositories.experiment_repo import ExperimentRepository
from ...database.repositories.log_repo import SystemLogRepository
from ...database.repositories.user_repo import UserRepository

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/system")
def system_overview():
    ds_count = DatasetRepository().count()
    exp_stats = ExperimentRepository().stats()
    return {
        "methods_count": len(METHOD_CATALOG),
        "datasets_count": ds_count,
        "experiments_count": exp_stats["total_experiments"],
        "best_accuracy": round(float(exp_stats["best_accuracy"] or 0.0), 1),
        "users_count": UserRepository().count(),
        "logs": SystemLogRepository().list_recent(limit=50),
    }
