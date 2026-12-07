"""Step-by-step MLP trace matching Panduan_Lengkap_Perhitungan_Metode_JST.docx and the Neuron Detail UI."""
from typing import Any, Dict, List, Optional
import numpy as np

from ....calculation_engine.precision_handler import fmt_num, fmt_weighted_sum
from ....calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail
from .backward import mlp_backward
from .forward import mlp_forward
from .loss import compute_mlp_loss
from .optimizer import MLPOptimizer


def build_mlp_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    x_sample: np.ndarray,
    t_sample: np.ndarray,
    weights_before: List[np.ndarray],
    biases_before: List[np.ndarray],
    hidden_activation: str,
    output_activation: str,
    loss_type: str,
    learning_rate: float,
    epoch_loss: float,
    epoch_acc: Optional[float],
    converged: bool,
    method_id: str = "mlp",
) -> Dict[str, Any]:
    x_2d = np.atleast_2d(x_sample)
    t_2d = np.atleast_2d(t_sample)

    cache = mlp_forward(x_2d, weights_before, biases_before, hidden_activation, output_activation)
    sample_loss = compute_mlp_loss(t_2d, cache["activations"][-1], loss_type=loss_type)
    grads = mlp_backward(t_2d, cache, weights_before, hidden_activation, output_activation, loss_type=loss_type)

    # Preview parameter update for this sample to show Sebelum -> Sesudah cleanly
    preview_opt = MLPOptimizer("sgd", learning_rate=learning_rate)
    weights_after, biases_after = preview_opt.step(weights_before, biases_before, grads["grad_w"], grads["grad_b"])

    neurons: List[Dict[str, Any]] = []
    weight_table: List[Dict[str, Any]] = []

    n_layers = len(weights_before)
    # Build neuron details for first hidden layer (or all hidden layers) and output layer
    for l_idx in range(n_layers):
        is_output = l_idx == n_layers - 1
        layer_role = "output" if is_output else "hidden"
        act_name = output_activation if is_output else hidden_activation
        a_prev = cache["activations"][l_idx][0]
        z_curr = cache["nets"][l_idx][0]
        a_curr = cache["activations"][l_idx + 1][0]
        delta_curr = grads["deltas"][l_idx][0]
        w_old_mat = weights_before[l_idx]
        w_new_mat = weights_after[l_idx]
        b_old_vec = biases_before[l_idx]
        b_new_vec = biases_after[l_idx]

        prefix = "y" if is_output else ("h" if n_layers <= 2 else f"h{l_idx + 1}_")
        src_name = "Input" if l_idx == 0 else (f"Hidden {l_idx}" if n_layers > 2 else "Hidden")

        for j in range(w_old_mat.shape[1]):
            nid = f"{prefix}{j + 1}"
            w_in_old = w_old_mat[:, j]
            w_in_new = w_new_mat[:, j]
            b_old_j = float(b_old_vec[j])
            b_new_j = float(b_new_vec[j])
            net_j = float(z_curr[j])
            act_j = float(a_curr[j])
            del_j = float(delta_curr[j])

            sum_expr = fmt_weighted_sum(a_prev, w_in_old, b_old_j, precision=2 if len(a_prev) > 3 else 4)
            t_j = float(t_2d[0, j]) if is_output and j < t_2d.shape[1] else None
            err_j = (t_j - act_j) if t_j is not None else float(act_j - (float(t_2d[0, 0]) if t_2d.shape[1] == 1 else act_j))
            if not is_output:
                # Propagated error contribution shown cleanly
                err_j = float(np.dot(grads["deltas"][l_idx + 1][0], weights_before[l_idx + 1][j, :]))

            formula_latex = (
                r"y = \frac{1}{1 + e^{-net}}" if act_name == "sigmoid" else (
                    r"y = \max(0, net)" if act_name == "relu" else (
                        r"y = \tanh(net)" if act_name == "tanh" else r"y = f(net)"
                    )
                )
            )
            sub_text = f"net_{nid} = {sum_expr} = {fmt_num(net_j, 4)}"

            neurons.append(
                build_neuron_detail(
                    neuron_id=nid,
                    layer=layer_role,
                    label=f"{nid} ({src_name} → {nid})",
                    net_input=net_j,
                    activation=act_j,
                    activation_name=act_name.capitalize(),
                    formula_latex=formula_latex,
                    substitution=sub_text,
                    weights_before=w_in_old.tolist(),
                    weights_after=w_in_new.tolist(),
                    bias_before=b_old_j,
                    bias_after=b_new_j,
                    target=t_j,
                    error=err_j,
                    delta=del_j,
                )
            )

            weight_table.append(
                {
                    "from_to": f"{src_name} → {nid}",
                    "weights": [round(float(v), 4) for v in w_new_mat[:, j]],
                    "bias": round(float(b_new_j), 4),
                }
            )

    # First hidden neuron & output neuron summary for the 4 numbered steps
    h_first = neurons[0]
    y_out_neuron = neurons[-1]
    steps = [
        {
            "step_no": 1,
            "title": "Input Layer → Hidden Layer",
            "description": "Meneruskan vektor fitur input x menuju neuron pada hidden layer.",
            "formula_latex": r"z_h = \sum_i x_i v_{ih} + b_h",
            "substitution_text": f"x = {[round(float(v), 4) for v in x_sample]}",
            "result": f"{len(x_sample)} fitur",
        },
        {
            "step_no": 2,
            "title": "Hitung net input (Σw·x + b)",
            "description": "Menghitung penjumlahan berbobot input terhadap bobot koneksi dan bias.",
            "formula_latex": r"net = \sum_i w_i \cdot x_i + b",
            "substitution_text": h_first["substitution"],
            "result": fmt_num(h_first["net_input"], 4),
        },
        {
            "step_no": 3,
            "title": f"Aktivasi dengan fungsi {hidden_activation}",
            "description": f"Menerapkan fungsi aktivasi {hidden_activation} pada net input hidden neuron.",
            "formula_latex": h_first["formula_latex"],
            "substitution_text": f"f({fmt_num(h_first['net_input'], 4)}) = {fmt_num(h_first['activation'], 4)}",
            "result": fmt_num(h_first["activation"], 4),
        },
        {
            "step_no": 4,
            "title": "Hidden Layer → Output Layer & Backprop",
            "description": "Menghitung prediksi output ŷ, loss, delta output δₒ, dan memperbarui bobot.",
            "formula_latex": r"\delta_o = (\hat{y} - t) \cdot f'(z_o), \quad \theta_{\text{baru}} = \theta_{\text{lama}} - \eta \nabla_\theta L",
            "substitution_text": f"ŷ = {fmt_num(y_out_neuron['activation'], 4)}, L = {fmt_num(sample_loss, 4)}, δₒ = {fmt_num(y_out_neuron['delta'] or 0.0, 4)}",
            "result": fmt_num(sample_loss, 4),
        },
    ]

    return build_epoch_trace(
        epoch=epoch,
        max_epochs=max_epochs,
        sample_index=sample_index,
        sample_name=f"Sampel #{sample_index + 1}",
        inputs=x_sample.tolist(),
        target=[round(float(v), 4) for v in t_2d[0]] if t_2d.shape[1] > 1 else round(float(t_2d[0, 0]), 4),
        steps=steps,
        neurons=neurons,
        weight_table=weight_table,
        loss=epoch_loss,
        accuracy=epoch_acc,
        converged=converged,
        method_id=method_id,
    )
