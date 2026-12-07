"""Authentication dependencies for FastAPI."""
from typing import Any, Dict, Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .security import decode_access_token
from ..database.repositories.user_repo import UserRepository

bearer_scheme = HTTPBearer(auto_error=False)


def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Optional[Dict[str, Any]]:
    if not credentials:
        return None
    payload = decode_access_token(credentials.credentials)
    if not payload or "user_id" not in payload:
        return None
    user = UserRepository().get_by_id(int(payload["user_id"]))
    if not user or not user.get("is_active", 1):
        return None
    return user


def get_current_user(
    user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> Dict[str, Any]:
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autentikasi diperlukan. Silakan login terlebih dahulu.",
        )
    return user
