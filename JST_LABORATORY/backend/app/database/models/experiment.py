"""Experiment model."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentModel:
    id: int
    name: str
    dataset_id: Optional[int]
    dataset_name: str
    method_id: str
    method_name: str
    architecture: str
    status: str
    epochs_run: int
    max_epochs: int
    accuracy: Optional[float]
    loss: Optional[float]
    created_at: str
