"""FastAPI dependencies."""
from .core.authentication import get_current_user, get_optional_user
from .core.authorization import require_admin, require_researcher
from .database.repositories.dataset_repo import DatasetRepository
from .database.repositories.experiment_repo import ExperimentRepository
from .database.repositories.log_repo import SystemLogRepository
from .database.repositories.user_repo import UserRepository

__all__ = [
    "get_current_user",
    "get_optional_user",
    "require_admin",
    "require_researcher",
    "DatasetRepository",
    "ExperimentRepository",
    "SystemLogRepository",
    "UserRepository",
]
