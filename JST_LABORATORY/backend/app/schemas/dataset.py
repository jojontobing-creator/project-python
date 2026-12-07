"""Dataset schemas."""
from typing import List, Optional
from pydantic import BaseModel


class DatasetColumnsUpdate(BaseModel):
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    task_type: Optional[str] = None
