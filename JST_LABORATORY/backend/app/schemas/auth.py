"""Authentication and user schemas."""
from typing import Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2)
    password: str = Field(..., min_length=3)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3)
    full_name: str = Field(..., min_length=2)
    email: str = Field(..., min_length=4)
    password: str = Field(..., min_length=4)
    role: str = Field(default="researcher")


class UserRoleUpdateRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[int] = None
