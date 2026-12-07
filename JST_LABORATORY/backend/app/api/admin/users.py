"""Admin users management API."""
from fastapi import APIRouter, Depends

from ...core.authorization import require_admin
from ...database.repositories.user_repo import UserRepository
from ...schemas.auth import UserRoleUpdateRequest

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/users")
def list_users():
    return {"users": UserRepository().list_all()}


@router.patch("/users/{user_id}")
def update_user(user_id: int, payload: UserRoleUpdateRequest, _=Depends(require_admin)):
    UserRepository().update_role_status(user_id, role=payload.role, is_active=payload.is_active)
    return {"updated": True, "user": UserRepository().get_by_id(user_id)}
