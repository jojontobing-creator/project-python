"""Step-by-step RBFN trace matching Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
from typing import Any, Dict, List, Optional
import numpy as np

from ....calculation_engine.precision_handler import fmt_num
from ....calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


def build_rbfn_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    x: np.ndarray,
    target: Any,
    centers: np.ndarray,
    sigmas: np.ndarray,
    sq_dists: np.ndarray,
    phi_vec: np.ndarray,
    beta: np.ndarray,
    bias_out: np.ndarray,
    y_pred: np.ndarray,
    loss: float,
    accuracy: Optional[float],
    converged: bool = True,
) -> Dict[str, Any]:
    k = len(centers)
    neurons: List[Dict[str, Any]] = []
    weight_table: List[Dict[str, Any]] = []

    for j in range(k):
        nid = f"h{j + 1}"
        c_j = centers[j]
        sig_j = float(sigmas[j])
        d2_j = float(sq_dists[j])
        phi_j = float(phi_vec[j])
        dist_terms = " + ".join(f"({fmt_num(x[i])} - {fmt_num(c_j[i])})²" for i in range(len(x)))
        sub_txt = f"d² = {dist_terms} = {fmt_num(d2_j)}; φ{j+1} = exp(-{fmt_num(d2_j)}/(2×{fmt_num(sig_j)}²)) = {fmt_num(phi_j)}"

        neurons.append(
            build_neuron_detail(
                neuron_id=nid,
                layer="hidden",
                label=f"{nid} (RBF Center {j+1})",
                net_input=d2_j,
                activation=phi_j,
                activation_name="Gaussian RBF",
                formula_latex=r"\phi_j(x) = \exp\left(-\frac{\|x - c_j\|^2}{2\sigma_j^2}\right)",
                substitution=sub_txt,
                weights_before=c_j.tolist(),
                weights_after=c_j.tolist(),
                bias_before=sig_j,
                bias_after=sig_j,
                extra={"center": [round(float(v), 4) for v in c_j], "sigma": round(sig_j, 4)},
            )
        )
        weight_table.append(
            {
                "from_to": f"Input → c{j+1}",
                "weights": [round(float(v), 4) for v in c_j],
                "bias": round(sig_j, 4),
            }
        )

    # Output neuron(s)
    n_out = len(y_pred)
    for o_idx in range(n_out):
        oid = f"y{o_idx + 1}"
        b_col = beta[:, o_idx]
        b0 = float(bias_out[o_idx])
        y_o = float(y_pred[o_idx])
        t_o = float(target[o_idx]) if isinstance(target, (list, np.ndarray)) else float(target)
        err_o = t_o - y_o
        terms = " + ".join(f"{fmt_num(b_col[j])}×{fmt_num(phi_vec[j])}" for j in range(k))
        sign = "+" if b0 >= 0 else "-"
        neurons.append(
            build_neuron_detail(
                neuron_id=oid,
                layer="output",
                label=f"{oid} (Output Linear)",
                net_input=y_o,
                activation=y_o,
                activation_name="Linear",
                formula_latex=r"\hat{y} = \sum_{j=1}^{K} \beta_j \phi_j(x) + b",
                substitution=f"ŷ = {terms} {sign} {fmt_num(abs(b0))} = {fmt_num(y_o)}",
                weights_before=b_col.tolist(),
                weights_after=b_col.tolist(),
                bias_before=b0,
                bias_after=b0,
                target=t_o,
                error=err_o,
                delta=err_o,
            )
        )
        weight_table.append(
            {
                "from_to": f"RBF → {oid}",
                "weights": [round(float(v), 4) for v in b_col],
                "bias": round(b0, 4),
            }
        )

    steps = [
        {
            "step_no": 1,
            "title": "Hitung Jarak Kuadrat ke Center (||x - cⱼ||²)",
            "description": "Menghitung jarak Euclidean kuadrat sampel input terhadap masing-masing pusat Gaussian.",
            "formula_latex": r"d_j^2 = \sum_{i=1}^{n} (x_i - c_{ji})^2",
            "substitution_text": ", ".join(f"d{j+1}²={fmt_num(sq_dists[j])}" for j in range(k)),
            "result": fmt_num(sq_dists[0]),
        },
        {
            "step_no": 2,
            "title": "Hitung Aktivasi Gaussian φⱼ(x)",
            "description": "Mengubah jarak menjadi respons basis radial bernilai antara 0 dan 1.",
            "formula_latex": r"\phi_j(x) = \exp\left(-\frac{d_j^2}{2\sigma_j^2}\right)",
            "substitution_text": ", ".join(f"φ{j+1}={fmt_num(phi_vec[j])}" for j in range(k)),
            "result": fmt_num(phi_vec[0]),
        },
        {
            "step_no": 3,
            "title": "Matriks Desain Φ & Estimasi Bobot β",
            "description": "Estimasi bobot output β menggunakan Least Squares / Ridge Regression.",
            "formula_latex": r"\beta = (\Phi^T \Phi + \lambda I)^{-1} \Phi^T t",
            "substitution_text": f"Baris Φ = {[round(float(v), 4) for v in phi_vec[:k]]}",
            "result": f"{k} center",
        },
        {
            "step_no": 4,
            "title": "Hitung Keluaran Linear RBFN",
            "description": "Menjumlahkan hasil kali bobot βⱼ dan aktivasi φⱼ(x) ditambah bias.",
            "formula_latex": r"\hat{y} = \sum_{j=1}^{K} \beta_j \phi_j(x) + b",
            "substitution_text": f"ŷ = {[round(float(v), 4) for v in y_pred]}",
            "result": fmt_num(float(y_pred[0])),
        },
    ]

    return build_epoch_trace(
        epoch=epoch,
        max_epochs=max_epochs,
        sample_index=sample_index,
        sample_name=f"Sampel #{sample_index + 1}",
        inputs=x.tolist(),
        target=round(float(target), 4) if not isinstance(target, (list, np.ndarray)) else [round(float(v), 4) for v in target],
        steps=steps,
        neurons=neurons,
        weight_table=weight_table,
        loss=loss,
        accuracy=accuracy,
        converged=converged,
        method_id="rbfn",
    )
