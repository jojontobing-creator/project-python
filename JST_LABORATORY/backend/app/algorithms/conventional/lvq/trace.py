"""Step-by-step LVQ trace matching Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
from typing import Any, Dict, List
import numpy as np

from ....calculation_engine.precision_handler import fmt_num
from ....calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


def build_lvq_trace(
    epoch: int,
    max_epochs: int,
    sample_index: int,
    x: np.ndarray,
    target_class: Any,
    protos_old: np.ndarray,
    proto_classes: List[Any],
    distances: np.ndarray,
    winner_idx: int,
    is_match: bool,
    protos_new: np.ndarray,
    learning_rate: float,
    loss: float,
    accuracy: float,
    converged: bool,
) -> Dict[str, Any]:
    neurons: List[Dict[str, Any]] = []
    weight_table: List[Dict[str, Any]] = []

    for j in range(len(protos_old)):
        nid = f"p{j + 1}"
        w0 = protos_old[j]
        w1 = protos_new[j]
        cls_j = proto_classes[j]
        d_j = float(distances[j])
        is_w = j == winner_idx
        terms = " + ".join(f"({fmt_num(x[i])} - {fmt_num(w0[i])})²" for i in range(len(x)))
        sub_txt = f"d{j+1} = √[{terms}] = {fmt_num(d_j)}"
        delta_vec = w1 - w0
        delta_norm = float(np.linalg.norm(delta_vec))

        neurons.append(
            build_neuron_detail(
                neuron_id=nid,
                layer="output",
                label=f"{nid} (Kelas {cls_j})" + (" ★ Pemenang" if is_w else ""),
                net_input=d_j,
                activation=1.0 / (1.0 + d_j),
                activation_name="Euclidean Similarity",
                formula_latex=r"d_j = \sqrt{\sum_{i=1}^{n} (x_i - w_{ji})^2}",
                substitution=sub_txt,
                weights_before=w0.tolist(),
                weights_after=w1.tolist(),
                bias_before=0.0,
                bias_after=0.0,
                target=float(target_class) if isinstance(target_class, (int, float)) else None,
                error=0.0 if is_match else 1.0,
                delta=delta_norm if is_match else -delta_norm,
                extra={"prototype_class": str(cls_j), "is_winner": is_w},
            )
        )
        weight_table.append(
            {
                "from_to": f"Input → {nid} (Cls {cls_j})",
                "weights": [round(float(v), 4) for v in w1],
                "bias": 0.0,
            }
        )

    winner_cls = proto_classes[winner_idx]
    rule_latex = (
        r"w^*_{\text{baru}} = w^*_{\text{lama}} + \eta (x - w^*_{\text{lama}})"
        if is_match
        else r"w^*_{\text{baru}} = w^*_{\text{lama}} - \eta (x - w^*_{\text{lama}})"
    )
    steps = [
        {
            "step_no": 1,
            "title": "Hitung Jarak Euclidean ke Semua Prototype",
            "description": "Menghitung jarak sampel input x ke setiap vektor prototype.",
            "formula_latex": r"d_j = \sqrt{\sum_i (x_i - w_{ji})^2}",
            "substitution_text": ", ".join(f"d(Cls {proto_classes[j]})={fmt_num(distances[j])}" for j in range(len(distances))),
            "result": fmt_num(distances[winner_idx]),
        },
        {
            "step_no": 2,
            "title": "Pilih Prototype Pemenang (w*)",
            "description": "Prototype dengan jarak Euclidean terkecil terpilih sebagai pemenang.",
            "formula_latex": r"w^* = \arg\min_j d_j",
            "substitution_text": f"Pemenang: p{winner_idx + 1} (Kelas {winner_cls}, jarak = {fmt_num(distances[winner_idx])})",
            "result": f"Kelas {winner_cls}",
        },
        {
            "step_no": 3,
            "title": "Bandingkan Kelas Pemenang & Target",
            "description": "Memeriksa apakah label prototype pemenang sama dengan target aktual.",
            "formula_latex": r"\text{Cocok} \iff \text{kelas}(w^*) = t",
            "substitution_text": f"Kelas pemenang ({winner_cls}) {'==' if is_match else '!='} target ({target_class})",
            "result": "Sama (+)" if is_match else "Beda (−)",
        },
        {
            "step_no": 4,
            "title": "Geser Prototype Pemenang",
            "description": "Prototype pemenang digeser mendekati input jika benar, atau menjauhi jika salah; prototype lain tetap.",
            "formula_latex": rule_latex,
            "substitution_text": f"w* baru = {[round(float(v), 4) for v in protos_new[winner_idx]]}",
            "result": f"η = {fmt_num(learning_rate)}",
        },
    ]

    return build_epoch_trace(
        epoch=epoch,
        max_epochs=max_epochs,
        sample_index=sample_index,
        sample_name=f"Sampel #{sample_index + 1}",
        inputs=x.tolist(),
        target=target_class,
        steps=steps,
        neurons=neurons,
        weight_table=weight_table,
        loss=loss,
        accuracy=accuracy,
        converged=converged,
        method_id="lvq",
    )
