"""Unified step-by-step calculation trace builder for neuron inspection UI."""
from typing import Any, Dict, List, Optional


def build_neuron_detail(
    neuron_id: str,
    layer: str,
    label: str,
    net_input: float,
    activation: float,
    activation_name: str,
    formula_latex: str,
    substitution: str,
    weights_before: List[float],
    weights_after: List[float],
    bias_before: float,
    bias_after: float,
    target: Optional[float] = None,
    error: Optional[float] = None,
    delta: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": neuron_id,
        "layer": layer,
        "label": label,
        "net_input": round(float(net_input), 6),
        "activation": round(float(activation), 6),
        "activation_name": activation_name,
        "target": round(float(target), 6) if target is not None else None,
        "error": round(float(error), 6) if error is not None else None,
        "delta": round(float(delta), 6) if delta is not None else None,
        "formula_latex": formula_latex,
        "substitution": substitution,
        "weights_before": [round(float(w), 6) for w in weights_before],
        "weights_after": [round(float(w), 6) for w in weights_after],
        "bias_before": round(float(bias_before), 6),
        "bias_after": round(float(bias_after), 6),
        "extra": extra or {},
    }


def build_epoch_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    sample_name: str,
    inputs: List[float],
    target: Any,
    steps: List[Dict[str, Any]],
    neurons: List[Dict[str, Any]],
    weight_table: List[Dict[str, Any]],
    loss: float,
    accuracy: Optional[float],
    converged: bool = False,
    method_id: str = "mlp",
) -> Dict[str, Any]:
    return {
        "method_id": method_id,
        "epoch": int(epoch),
        "max_epochs": int(max_epochs),
        "sample_index": int(sample_index),
        "sample_name": sample_name,
        "inputs": [round(float(v), 6) for v in inputs],
        "target": target,
        "steps": steps,
        "neurons": neurons,
        "weight_table": weight_table,
        "metrics": {
            "iteration": f"{epoch} / {max_epochs}",
            "loss": round(float(loss), 6),
            "accuracy": round(float(accuracy), 2) if accuracy is not None else None,
            "status": "Konvergen" if converged else "Berjalan",
        },
    }
