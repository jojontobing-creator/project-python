"""User profile API."""
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends

from ...core.authentication import get_optional_user

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/profile")
def get_profile(user: Optional[Dict[str, Any]] = Depends(get_optional_user)):
    if not user:
        return {
            "authenticated": False,
            "user": {"id": 0, "username": "administrator", "full_name": "Administrator", "role": "admin", "initials": "AD"},
        }
    parts = (user.get("full_name") or user.get("username") or "AD").split()
    initials = "".join(p[0].upper() for p in parts[:2]) or "AD"
    return {"authenticated": True, "user": {**user, "initials": initials}}
