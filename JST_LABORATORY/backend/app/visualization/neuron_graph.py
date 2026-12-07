"""Neuron graph payload helper."""
from typing import Any, Dict


def format_neuron_graph(arch_graph: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "layers": arch_graph.get("layers", []),
        "nodes": arch_graph.get("nodes", []),
        "edges": arch_graph.get("edges", []),
    }
