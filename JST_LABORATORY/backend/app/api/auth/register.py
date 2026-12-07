"""Registration API."""
from fastapi import APIRouter, HTTPException, status

from ...core.security import create_access_token, hash_password
from ...database.repositories.log_repo import SystemLogRepository
from ...database.repositories.user_repo import UserRepository
from ...schemas.auth import RegisterRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", status_code=201)
def register(payload: RegisterRequest):
    repo = UserRepository()
    if repo.get_by_username(payload.username) or repo.get_by_username(payload.email):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username atau email sudah terdaftar.")
    role = payload.role if payload.role in {"researcher", "student"} else "researcher"
    uid = repo.create(
        username=payload.username,
        full_name=payload.full_name,
        email=payload.email,
        password_hash=hash_password(payload.password),
        role=role,
    )
    token = create_access_token({"user_id": uid, "username": payload.username, "role": role})
    SystemLogRepository().add("INFO", "auth", f"Akun baru '{payload.username}' terdaftar.", uid)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": uid, "username": payload.username, "full_name": payload.full_name, "email": payload.email, "role": role},
    }
