"""User model."""
from dataclasses import dataclass


@dataclass
class UserModel:
    id: int
    username: str
    full_name: str
    email: str
    role: str
    is_active: bool
    created_at: str
