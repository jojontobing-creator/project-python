"""Calculation trace API: experiment traces & interactive manual Panduan JST calculator."""
from typing import Optional
import numpy as np
from fastapi import APIRouter, HTTPException, Query

from ...algorithms.conventional.adaline.gradient import adaline_forward_and_error
from ...algorithms.conventional.adaline.trace import build_adaline_trace
from ...algorithms.conventional.adaline.update import adaline_update
from ...algorithms.conventional.lvq.distance import compute_prototype_distances
from ...algorithms.conventional.lvq.trace import build_lvq_trace
from ...algorithms.conventional.lvq.update import lvq_update
from ...algorithms.conventional.lvq.winner import select_winner
from ...algorithms.conventional.mlp.trace import build_mlp_trace
from ...algorithms.conventional.perceptron.forward import perceptron_forward
from ...algorithms.conventional.perceptron.trace import build_perceptron_trace
from ...algorithms.conventional.perceptron.update import perceptron_update
from ...algorithms.conventional.rbfn.gaussian import rbf_activations
from ...algorithms.conventional.rbfn.trace import build_rbfn_trace
from ...database.repositories.experiment_repo import ExperimentRepository
from ...schemas.calculation import ManualCalculationRequest

router = APIRouter(prefix="/api/calculations", tags=["calculations"])


@router.get("/experiment/{experiment_id}/trace")
def get_experiment_trace(experiment_id: int, epoch: Optional[int] = Query(default=None)):
    repo = ExperimentRepository()
    exp = repo.get_by_id(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Eksperimen tidak ditemukan.")
    epochs = repo.get_trace_epochs(experiment_id)
    target_epoch = epoch if epoch is not None else (epochs[-1] if epochs else 1)
    traces = repo.get_traces(experiment_id, epoch=target_epoch)
    vis = exp.get("result", {}).get("visualizations", {})
    return {
        "experiment": {
            "id": exp["id"],
            "name": exp["name"],
            "method_id": exp["method_id"],
            "method_name": exp["method_name"],
            "architecture": exp["architecture"],
            "epochs_run": exp["epochs_run"],
            "max_epochs": exp["max_epochs"],
            "accuracy": exp["accuracy"],
            "loss": exp["loss"],
        },
        "available_epochs": epochs,
        "current_epoch": target_epoch,
        "trace": traces[0] if traces else None,
        "architecture_graph": vis.get("architecture_graph"),
        "neuron_trajectories": vis.get("activations", {}).get("neuron_trajectories"),
    }


@router.post("/manual")
def compute_manual_example(payload: ManualCalculationRequest):
    """Exact manual calculation step-by-step matching Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
    m = payload.method_id.lower().strip()
    p = payload.params

    if m == "perceptron":
        x = np.array(payload.inputs or [1.0, 1.0], dtype=float)
        t = float(payload.target if payload.target is not None else 1.0)
        w0 = np.array(p.get("weights", [0.2, -0.1]), dtype=float)
        b0 = float(p.get("bias", 0.0))
        lr = float(p.get("learning_rate", 0.1))
        th = float(p.get("threshold", 0.0))
        net, yh = perceptron_forward(x, w0, b0, threshold=th)
        w1, b1, err = perceptron_update(x, w0, b0, t, yh, learning_rate=lr)
        trace = build_perceptron_trace(1, 1, 0, x, t, w0, b0, net, yh, err, w1, b1, lr, th, err ** 2, 100.0 if err == 0 else 0.0, err == 0)
        return {"trace": trace}

    if m == "adaline":
        x = np.array(payload.inputs or [1.0, 1.0], dtype=float)
        t = float(payload.target if payload.target is not None else 1.0)
        w0 = np.array(p.get("weights", [0.2, -0.1]), dtype=float)
        b0 = float(p.get("bias", 0.0))
        lr = float(p.get("learning_rate", 0.1))
        y_out, err, s_loss = adaline_forward_and_error(x, w0, b0, t)
        w1, b1 = adaline_update(x, w0, b0, err, learning_rate=lr)
        trace = build_adaline_trace(1, 1, 0, x, t, w0, b0, y_out, err, s_loss, w1, b1, lr, s_loss, None, False)
        return {"trace": trace}

    if m in {"mlp", "backpropagation"}:
        x = np.array(payload.inputs or [1.0, 0.0], dtype=float)
        t = np.array([float(payload.target if payload.target is not None else 1.0)], dtype=float)
        V = np.array(p.get("v_weights", [[0.2], [-0.1]]), dtype=float)
        bh = np.array(p.get("b_hidden", [0.1]), dtype=float)
        W = np.array(p.get("w_weights", [[0.3]]), dtype=float)
        bo = np.array(p.get("b_output", [-0.2]), dtype=float)
        lr = float(p.get("learning_rate", 0.1))
        trace = build_mlp_trace(1, 1, 0, x, t, [V, W], [bh, bo], "sigmoid", "sigmoid", "mse", lr, 0.1285, None, False)
        return {"trace": trace}

    if m == "rbfn":
        x = np.array(payload.inputs or [1.0, 1.0], dtype=float)
        t = float(payload.target if payload.target is not None else 0.5)
        centers = np.array(p.get("centers", [[0.0, 0.0], [2.0, 2.0]]), dtype=float)
        sigmas = np.array(p.get("sigmas", [1.0, 1.0]), dtype=float)
        beta = np.array(p.get("beta", [[0.6], [0.4]]), dtype=float)
        bias_out = np.array(p.get("bias_out", [0.1]), dtype=float)
        phi, sq_dists = rbf_activations(x, centers, sigmas, add_bias=False)
        y_pred = phi[0] @ beta + bias_out
        loss = float(0.5 * (t - y_pred[0]) ** 2)
        trace = build_rbfn_trace(1, 1, 0, x, t, centers, sigmas, sq_dists[0], phi[0], beta, bias_out, y_pred, loss, None, True)
        return {"trace": trace}

    if m == "lvq":
        x = np.array(payload.inputs or [1.0, 1.0], dtype=float)
        t_lbl = payload.target_label or "A"
        protos = np.array(p.get("prototypes", [[0.5, 0.5], [2.0, 2.0]]), dtype=float)
        p_cls = p.get("prototype_classes", ["A", "B"])
        lr = float(p.get("learning_rate", 0.2))
        dists = compute_prototype_distances(x, protos)
        w_idx, _ = select_winner(dists)
        protos_new, is_match = lvq_update(x, protos, np.array(p_cls), w_idx, t_lbl, learning_rate=lr)
        trace = build_lvq_trace(1, 1, 0, x, t_lbl, protos, p_cls, dists, w_idx, is_match, protos_new, lr, float(dists[w_idx]), 100.0 if is_match else 0.0, is_match)
        return {"trace": trace}

    raise HTTPException(status_code=400, detail=f"Contoh manual belum tersedia untuk metode {payload.method_id}.")
