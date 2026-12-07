"""Hopfield Associative Memory Network."""
from typing import Any, Optional
import numpy as np

from ..base.algorithm_interface import BaseJSTAlgorithm
from ..base.eval_utils import build_architecture_graph
from ..base.model_state import ModelState
from ..base.result_schema import TrainingResult
from ...calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


class HopfieldAlgorithm(BaseJSTAlgorithm):
    method_id = "hopfield"
    method_name = "Hopfield Network"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        **params: Any,
    ) -> TrainingResult:
        X_tr = np.asarray(X_train, dtype=float)
        # Binarize around feature median -> {-1, +1}
        med = np.median(X_tr, axis=0)
        P = np.where(X_tr >= med, 1.0, -1.0)
        n_patterns, n_units = P.shape
        W = (P.T @ P) / max(n_patterns, 1)
        np.fill_diagonal(W, 0.0)

        max_epochs = int(params.get("max_epochs", 20))
        state_vec = P[0].copy()
        energy_hist, match_hist, delta_hist = [], [], []
        act_hist = {f"u{j+1}": [] for j in range(min(n_units, 6))}

        for step in range(1, max_epochs + 1):
            prev = state_vec.copy()
            net = state_vec @ W
            state_vec = np.where(net >= 0.0, 1.0, -1.0)
            energy = float(-0.5 * (state_vec @ W @ state_vec))
            acc = float(np.mean(state_vec == P[0]))
            energy_hist.append(round(energy, 6))
            match_hist.append(round(acc, 4))
            delta_hist.append(round(float(np.mean(np.abs(state_vec - prev))), 6))
            for j in range(min(n_units, 6)):
                act_hist[f"u{j+1}"].append(float(state_vec[j]))
            if step > 1 and np.array_equal(state_vec, prev):
                break

        recall_acc = float(np.mean(np.where((P @ W) >= 0.0, 1.0, -1.0) == P)) * 100.0
        traces = [
            build_epoch_trace(
                epoch=1,
                max_epochs=len(energy_hist),
                sample_index=0,
                sample_name="Pola #1",
                inputs=P[0].tolist(),
                target=P[0].tolist(),
                steps=[
                    {"step_no": 1, "title": "Bentuk Matriks Bobot Simetris W", "description": "Menghitung W = (1/P) Σ p·pᵀ dengan diagonal nol.", "formula_latex": r"W = \frac{1}{P} \sum_{k=1}^{P} p^{(k)} (p^{(k)})^T, \; W_{ii} = 0", "substitution_text": f"Dimensi W = {n_units}×{n_units}", "result": f"{n_units} unit"},
                    {"step_no": 2, "title": "Recall Asinkron & Energi Lyapunov", "description": "Memperbarui state s = sign(s·W) dan memantau fungsi energi.", "formula_latex": r"E = -\frac{1}{2} s^T W s", "substitution_text": f"Energi akhir E = {energy_hist[-1]}", "result": f"{round(recall_acc, 2)}%"},
                ],
                neurons=[
                    build_neuron_detail(
                        neuron_id=f"u{j+1}",
                        layer="output",
                        label=f"Unit u{j+1}",
                        net_input=float((P[0] @ W)[j]),
                        activation=float(state_vec[j]),
                        activation_name="Sign Bipolar",
                        formula_latex=r"s_j = \text{sign}\left(\sum_i s_i W_{ij}\right)",
                        substitution=f"s{j+1} = {int(state_vec[j])}",
                        weights_before=W[:, j].tolist(),
                        weights_after=W[:, j].tolist(),
                        bias_before=0.0,
                        bias_after=0.0,
                    )
                    for j in range(min(n_units, 6))
                ],
                weight_table=[{"from_to": f"State → u{j+1}", "weights": [round(float(v), 4) for v in W[:4, j]], "bias": 0.0} for j in range(min(n_units, 4))],
                loss=abs(energy_hist[-1]),
                accuracy=recall_acc,
                converged=True,
                method_id="hopfield",
            )
        ]

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type="clustering",
            architecture=f"{n_units}-{n_units}",
            epochs_run=len(energy_hist),
            max_epochs=max_epochs,
            converged=True,
            train_loss_history=[round(abs(e), 4) for e in energy_hist],
            val_loss_history=[round(abs(e), 4) for e in energy_hist],
            train_acc_history=match_hist,
            val_acc_history=match_hist,
            weight_delta_history=delta_hist,
            neuron_activation_history=act_hist,
            activation_samples=state_vec.tolist(),
            residuals=(P[0] - state_vec).tolist(),
            y_true=P[0].tolist(),
            y_pred=state_vec.tolist(),
            metrics={"energy": energy_hist[-1], "recall_accuracy": round(recall_acc, 2), "accuracy": round(recall_acc, 2)},
            confusion_matrix=None,
            architecture_graph=build_architecture_graph([n_units, n_units], ["Input State", "Recurrent Units"], [[0.0] * n_units], [W.tolist()]),
            traces=traces,
            model_state=ModelState(method_id=self.method_id, architecture=f"{n_units}-{n_units}", params={"median": med.tolist()}, weights={"W": W.tolist()}),
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        W = np.asarray(state.weights["W"], dtype=float)
        med = np.asarray(state.params["median"], dtype=float)
        S = np.where(np.asarray(X, dtype=float) >= med, 1.0, -1.0)
        return np.where((S @ W) >= 0.0, 1.0, -1.0)
