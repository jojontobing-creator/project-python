"""Serializable model state container."""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class ModelState:
    method_id: str
    architecture: str
    params: Dict[str, Any] = field(default_factory=dict)
    weights: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
