"""Step-by-step Perceptron trace matching Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
from typing import Any, Dict, List
import numpy as np

from ....calculation_engine.precision_handler import fmt_num, fmt_weighted_sum
from ....calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


def build_perceptron_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    x: np.ndarray,
    target: float,
    w_old: np.ndarray,
    b_old: float,
    net: float,
    y_hat: float,
    error: float,
    w_new: np.ndarray,
    b_new: float,
    learning_rate: float,
    threshold: float,
    loss: float,
    accuracy: float,
    converged: bool,
    bipolar: bool = False,
) -> Dict[str, Any]:
    sum_expr = fmt_weighted_sum(x, w_old, b_old, precision=4)
    act_cond = f"net = {fmt_num(net)} {'≥' if net >= threshold else '<'} {fmt_num(threshold)} ⇒ ŷ = {int(y_hat)}"
    delta_b = learning_rate * error

    steps: List[Dict[str, Any]] = [
        {
            "step_no": 1,
            "title": "Hitung Net Input (Σw·x + b)",
            "description": "Menjumlahkan hasil perkalian fitur input dengan bobot lalu ditambah bias.",
            "formula_latex": r"net = \sum_{i=1}^{n} x_i w_i + b",
            "substitution_text": f"net = {sum_expr} = {fmt_num(net)}",
            "result": fmt_num(net),
        },
        {
            "step_no": 2,
            "title": "Aktivasi Fungsi Step / Threshold",
            "description": "Menentukan kelas prediksi ŷ berdasarkan ambang batas (threshold).",
            "formula_latex": r"\hat{y} = \begin{cases} 1 & net \ge \theta \\ 0 & net < \theta \end{cases}" if not bipolar else r"\hat{y} = \begin{cases} +1 & net \ge \theta \\ -1 & net < \theta \end{cases}",
            "substitution_text": act_cond,
            "result": str(int(y_hat)),
        },
        {
            "step_no": 3,
            "title": "Hitung Error (t − ŷ)",
            "description": "Membandingkan target aktual t dengan kelas prediksi ŷ.",
            "formula_latex": r"e = t - \hat{y}",
            "substitution_text": f"e = {fmt_num(target)} - {fmt_num(y_hat)} = {fmt_num(error)}",
            "result": fmt_num(error),
        },
        {
            "step_no": 4,
            "title": "Update Bobot & Bias",
            "description": "Bobot diperbarui hanya jika error ≠ 0 menggunakan aturan Perceptron." if error != 0 else "Karena error = 0, bobot dan bias tetap tidak berubah.",
            "formula_latex": r"w_i(\text{baru}) = w_i(\text{lama}) + \eta (t - \hat{y}) x_i",
            "substitution_text": (
                f"w baru = {[round(float(v), 4) for v in w_new]}, b baru = {fmt_num(b_new)} (Δb = {fmt_num(delta_b)})"
            ),
            "result": f"b = {fmt_num(b_new)}",
        },
    ]

    neuron = build_neuron_detail(
        neuron_id="y1",
        layer="output",
        label="y1 (Perceptron)",
        net_input=net,
        activation=y_hat,
        activation_name="Step" if not bipolar else "Bipolar Step",
        formula_latex=r"\hat{y} = f(net), \quad net = \sum x_i w_i + b",
        substitution=f"net = {sum_expr} = {fmt_num(net)} ⇒ ŷ = {int(y_hat)}",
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
        loss=loss,
        accuracy=accuracy,
        converged=converged,
        method_id="perceptron",
    )
