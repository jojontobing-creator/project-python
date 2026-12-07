"""Role-based authorization helpers."""
from typing import Any, Dict, Iterable
from fastapi import Depends, HTTPException, status

from .authentication import get_current_user


def require_roles(*allowed_roles: str):
    allowed = set(allowed_roles)

    def _checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user.get("role") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Anda tidak memiliki izin untuk mengakses fitur ini.",
            )
        return user

    return _checker


require_admin = require_roles("admin")
require_researcher = require_roles("admin", "researcher")
