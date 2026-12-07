"""Shared evaluation metrics and architecture graph builder for JST algorithms."""
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[List[Any]] = None) -> Dict[str, Any]:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    acc = float(accuracy_score(yt, yp)) * 100.0
    prec = float(precision_score(yt, yp, average="macro", zero_division=0)) * 100.0
    rec = float(recall_score(yt, yp, average="macro", zero_division=0)) * 100.0
    f1 = float(f1_score(yt, yp, average="macro", zero_division=0)) * 100.0

    uniq = sorted(set(yt.tolist()) | set(yp.tolist()))
    cm = confusion_matrix(yt, yp, labels=uniq)
    display_labels = [str(labels[int(u)]) if labels and isinstance(u, (int, np.integer)) and 0 <= int(u) < len(labels) else str(u) for u in uniq]

    return {
        "metrics": {
            "accuracy": round(acc, 2),
            "precision": round(prec, 2),
            "recall": round(rec, 2),
            "f1_score": round(f1, 2),
        },
        "confusion_matrix": {
            "labels": display_labels,
            "matrix": cm.tolist(),
        },
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    # Pseudo-accuracy for display consistency: R2 clamped or 1 - NRMSE
    var = float(np.var(yt))
    r2 = 1.0 - (mse / var) if var > 1e-12 else (1.0 if mse < 1e-9 else 0.0)
    return {
        "metrics": {
            "mae": round(mae, 6),
            "mse": round(mse, 6),
            "rmse": round(rmse, 6),
            "r2": round(r2, 4),
            "accuracy": round(max(0.0, min(100.0, r2 * 100.0)), 2),
        },
        "confusion_matrix": None,
    }


def build_architecture_graph(
    layer_sizes: List[int],
    layer_names: List[str],
    biases: List[List[float]],
    weights: List[List[List[float]]],
    feature_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
    layer_activations: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """
    Create structured graph JSON consumed by the SVG/Canvas Neuron Renderer
    in both Dashboard and Detail Perhitungan Neuron pages.
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    for l_idx, size in enumerate(layer_sizes):
        is_input = l_idx == 0
        is_output = l_idx == len(layer_sizes) - 1
        role = "input" if is_input else ("output" if is_output else "hidden")
        prefix = "x" if is_input else ("y" if is_output else "h")
        for n_idx in range(size):
            nid = f"{prefix}{n_idx + 1}"
            if len(layer_sizes) > 3 and role == "hidden":
                nid = f"h{l_idx}_{n_idx + 1}"
            label = nid
            if is_input and feature_names and n_idx < len(feature_names):
                label = feature_names[n_idx]
            elif is_output and output_names and n_idx < len(output_names):
                label = output_names[n_idx]
            bias_val = None
            if not is_input and l_idx - 1 < len(biases) and n_idx < len(biases[l_idx - 1]):
                bias_val = round(float(biases[l_idx - 1][n_idx]), 4)
            act_val = None
            if layer_activations and l_idx < len(layer_activations) and n_idx < len(layer_activations[l_idx]):
                act_val = round(float(layer_activations[l_idx][n_idx]), 4)
            nodes.append(
                {
                    "id": nid,
                    "layer_index": l_idx,
                    "node_index": n_idx,
                    "role": role,
                    "label": nid,
                    "display_name": label,
                    "bias": bias_val,
                    "activation": act_val,
                }
            )

    # Build edges between consecutive layers
    layer_node_ids: List[List[str]] = []
    cursor = 0
    for size in layer_sizes:
        layer_node_ids.append([nodes[cursor + i]["id"] for i in range(size)])
        cursor += size

    for l_idx, w_mat in enumerate(weights):
        src_ids = layer_node_ids[l_idx]
        dst_ids = layer_node_ids[l_idx + 1]
        for i, src_id in enumerate(src_ids):
            for j, dst_id in enumerate(dst_ids):
                w_val = float(w_mat[i][j]) if i < len(w_mat) and j < len(w_mat[i]) else 0.0
                edges.append(
                    {
                        "source": src_id,
                        "target": dst_id,
                        "weight": round(w_val, 4),
                    }
                )

    layer_summary = []
    for l_idx, size in enumerate(layer_sizes):
        mean_b = round(float(np.mean(biases[l_idx - 1])), 4) if l_idx > 0 and l_idx - 1 < len(biases) and len(biases[l_idx - 1]) else None
        layer_summary.append(
            {
                "index": l_idx,
                "name": layer_names[l_idx] if l_idx < len(layer_names) else f"Layer {l_idx}",
                "neurons": size,
                "mean_bias": mean_b,
            }
        )

    return {
        "layers": layer_summary,
        "nodes": nodes,
        "edges": edges,
    }
