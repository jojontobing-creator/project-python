"""Login API."""
from fastapi import APIRouter, HTTPException, status

from ...core.security import create_access_token, verify_password
from ...database.repositories.log_repo import SystemLogRepository
from ...database.repositories.user_repo import UserRepository
from ...schemas.auth import LoginRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login")
def login(payload: LoginRequest):
    repo = UserRepository()
    user = repo.get_by_username(payload.username)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Username atau password salah.")
    if not user.get("is_active", 1):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Akun sedang dinonaktifkan.")
    token = create_access_token({"user_id": user["id"], "username": user["username"], "role": user["role"]})
    SystemLogRepository().add("INFO", "auth", f"User '{user['username']}' berhasil login.", user["id"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "username": user["username"],
            "full_name": user["full_name"],
            "email": user["email"],
            "role": user["role"],
        },
    }
