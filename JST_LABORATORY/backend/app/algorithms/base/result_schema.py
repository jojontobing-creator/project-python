"""Unified training result schema across all JST methods."""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .model_state import ModelState


@dataclass
class TrainingResult:
    method_id: str
    method_name: str
    task_type: str
    architecture: str
    epochs_run: int
    max_epochs: int
    converged: bool
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[float] = field(default_factory=list)
    train_acc_history: List[float] = field(default_factory=list)
    val_acc_history: List[float] = field(default_factory=list)
    weight_delta_history: List[float] = field(default_factory=list)
    neuron_activation_history: Dict[str, List[float]] = field(default_factory=dict)
    activation_samples: List[float] = field(default_factory=list)
    residuals: List[float] = field(default_factory=list)
    y_true: List[Any] = field(default_factory=list)
    y_pred: List[Any] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    confusion_matrix: Optional[Dict[str, Any]] = None
    architecture_graph: Dict[str, Any] = field(default_factory=dict)
    traces: List[Dict[str, Any]] = field(default_factory=list)
    model_state: Optional[ModelState] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data
