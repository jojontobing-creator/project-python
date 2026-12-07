"""System log model."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class SystemLogModel:
    id: int
    level: str
    module: str
    message: str
    user_id: Optional[int]
    created_at: str
