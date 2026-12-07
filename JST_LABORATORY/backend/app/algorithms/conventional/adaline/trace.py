"""Step-by-step Adaline trace matching Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
from typing import Any, Dict, List, Optional
import numpy as np

from ....calculation_engine.precision_handler import fmt_num, fmt_weighted_sum
from ....calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


def build_adaline_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    x: np.ndarray,
    target: float,
    w_old: np.ndarray,
    b_old: float,
    y_out: float,
    error: float,
    sample_loss: float,
    w_new: np.ndarray,
    b_new: float,
    learning_rate: float,
    epoch_mse: float,
    accuracy: Optional[float],
    converged: bool,
) -> Dict[str, Any]:
    sum_expr = fmt_weighted_sum(x, w_old, b_old, precision=4)
    y_recalc = float(np.dot(x, w_new) + b_new)
    delta_b = learning_rate * error

    steps: List[Dict[str, Any]] = [
        {
            "step_no": 1,
            "title": "Hitung Keluaran Linear (y)",
            "description": "Menghitung keluaran linear tanpa fungsi threshold sebelum pembaruan.",
            "formula_latex": r"y = \sum_{i=1}^{n} x_i w_i + b",
            "substitution_text": f"y = {sum_expr} = {fmt_num(y_out)}",
            "result": fmt_num(y_out),
        },
        {
            "step_no": 2,
            "title": "Hitung Error (e = t − y)",
            "description": "Selisih antara target t dan keluaran linear y.",
            "formula_latex": r"e = t - y",
            "substitution_text": f"e = {fmt_num(target)} - {fmt_num(y_out)} = {fmt_num(error)}",
            "result": fmt_num(error),
        },
        {
            "step_no": 3,
            "title": "Hitung Loss Kuadrat (E)",
            "description": "Mengukur error kuadrat setengah untuk penurunan gradien.",
            "formula_latex": r"E = \frac{1}{2}(t - y)^2",
            "substitution_text": f"E = ½({fmt_num(error)})² = {fmt_num(sample_loss)}",
            "result": fmt_num(sample_loss),
        },
        {
            "step_no": 4,
            "title": "Update Bobot & Bias (Aturan Delta)",
            "description": "Memperbarui bobot dan bias menggunakan aturan Widrow-Hoff / Delta.",
            "formula_latex": r"w_i(\text{baru}) = w_i(\text{lama}) + \eta (t - y) x_i",
            "substitution_text": f"Δb = {fmt_num(learning_rate)} × {fmt_num(error)} = {fmt_num(delta_b)}; y setelah update = {fmt_num(y_recalc)}",
            "result": f"y' = {fmt_num(y_recalc)}",
        },
    ]

    neuron = build_neuron_detail(
        neuron_id="y1",
        layer="output",
        label="y1 (Adaline Linear)",
        net_input=y_out,
        activation=y_out,
        activation_name="Linear",
        formula_latex=r"y = \sum x_i w_i + b, \quad E = \frac{1}{2}(t - y)^2",
        substitution=f"y = {sum_expr} = {fmt_num(y_out)}; E = {fmt_num(sample_loss)}",
        weights_before=w_old.tolist(),
        weights_after=w_new.tolist(),
        bias_before=b_old,
        bias_after=b_new,
        target=target,
        error=error,
        delta=delta_b,
    )

    weight_table = [
        {
            "from_to": "Input → y1",
            "weights": [round(float(w), 4) for w in w_new],
            "bias": round(float(b_new), 4),
        }
    ]

    return build_epoch_trace(
        epoch=epoch,
        max_epochs=max_epochs,
        sample_index=sample_index,
        sample_name=f"Sampel #{sample_index + 1}",
        inputs=x.tolist(),
        target=round(float(target), 4),
        steps=steps,
        neurons=[neuron],
        weight_table=weight_table,
        loss=epoch_mse,
        accuracy=accuracy,
        converged=converged,
        method_id="adaline",
    )
