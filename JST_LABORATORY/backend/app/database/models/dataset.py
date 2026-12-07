"""Dataset model."""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DatasetModel:
    id: int
    name: str
    filename: str
    file_path: str
    source_type: str
    task_type: str
    row_count: int
    col_count: int
    target_column: Optional[str]
    feature_columns: List[str]
    created_at: str
