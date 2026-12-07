"""Hebbian Learning algorithm."""
from typing import Any, Dict, List, Optional
import numpy as np

from ..base.algorithm_interface import BaseJSTAlgorithm
from ..base.eval_utils import build_architecture_graph, compute_classification_metrics
from ..base.model_state import ModelState
from ..base.result_schema import TrainingResult
from ...calculation_engine.precision_handler import fmt_num
from ...calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


class HebbAlgorithm(BaseJSTAlgorithm):
    method_id = "hebb"
    method_name = "Hebb Rule"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        **params: Any,
    ) -> TrainingResult:
        if y_train is None:
            raise ValueError("Hebb Rule memerlukan target kelas untuk pembaruan Δw = x · y.")
        if str(params.get("task_type", "classification")).lower() == "regression":
            raise ValueError("Metode Hebb Rule hanya mendukung klasifikasi biner/bipolar, bukan regresi kontinu.")
        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        n_samples, n_features = X_tr.shape
        uniq = sorted(set(y_tr.tolist()))
        high_cls = uniq[-1] if len(uniq) >= 2 else 1.0
        low_cls = uniq[0] if len(uniq) >= 2 else 0.0
        y_bip = np.where(y_tr == high_cls, 1.0, -1.0)

        w = np.zeros(n_features, dtype=float)
        b = 0.0
        loss_hist, acc_hist, delta_hist = [], [], []
        act_hist = {"y1": []}
        traces = []

        for idx in range(n_samples):
            w0, b0 = w.copy(), b
            x_i = X_tr[idx]
            t_i = float(y_bip[idx])
            w = w + x_i * t_i
            b = b + t_i
            preds = np.where((X_tr @ w + b) >= 0.0, 1.0, -1.0)
            acc = float(np.mean(preds == y_bip))
            loss = float(np.mean((y_bip - np.tanh(X_tr @ w + b)) ** 2))
            loss_hist.append(round(loss, 6))
            acc_hist.append(round(acc, 4))
            delta_hist.append(round(float(np.mean(np.abs(w - w0))), 6))
            act_hist["y1"].append(round(float(np.mean(preds)), 4))

            if idx == 0 or idx == n_samples - 1 or idx % max(1, n_samples // 15) == 0:
                net_i = float(np.dot(x_i, w) + b)
                yh_i = 1.0 if net_i >= 0.0 else -1.0
                traces.append(
                    build_epoch_trace(
                        epoch=idx + 1,
                        max_epochs=n_samples,
                        sample_index=idx,
                        sample_name=f"Sampel #{idx + 1}",
                        inputs=x_i.tolist(),
                        target=t_i,
                        steps=[
                            {"step_no": 1, "title": "Update Bobot Hebb (Δw = x · t)", "description": "Menambahkan hasil kali input dan target bipolar ke bobot.", "formula_latex": r"w_{\text{baru}} = w_{\text{lama}} + x \cdot t", "substitution_text": f"w baru = {[round(float(v), 4) for v in w]}", "result": fmt_num(b)},
                            {"step_no": 2, "title": "Hitung Net & Aktivasi Bipolar", "description": "Menentukan keluaran y = sign(x·w + b).", "formula_latex": r"net = \sum x_i w_i + b", "substitution_text": f"net = {fmt_num(net_i)} ⇒ ŷ = {int(yh_i)}", "result": str(int(yh_i))},
                        ],
                        neurons=[
                            build_neuron_detail(
                                neuron_id="y1",
                                layer="output",
                                label="y1 (Hebb)",
                                net_input=net_i,
                                activation=yh_i,
                                activation_name="Bipolar Step",
                                formula_latex=r"w_i = w_i + x_i t, \quad b = b + t",
                                substitution=f"net = {fmt_num(net_i)}",
                                weights_before=w0.tolist(),
                                weights_after=w.tolist(),
                                bias_before=b0,
                                bias_after=b,
                                target=t_i,
                                error=t_i - yh_i,
                                delta=t_i,
                            )
                        ],
                        weight_table=[{"from_to": "Input → y1", "weights": [round(float(v), 4) for v in w], "bias": round(float(b), 4)}],
                        loss=loss,
                        accuracy=acc * 100.0,
                        converged=(idx == n_samples - 1),
                        method_id="hebb",
                    )
                )

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        y_eval = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
        eval_bip = np.where((X_eval @ w + b) >= 0.0, 1.0, -1.0)
        y_pred = np.where(eval_bip == 1.0, high_cls, low_cls)
        eval_out = compute_classification_metrics(y_eval, y_pred, labels=params.get("class_labels"))

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type="classification",
            architecture=f"{n_features}-1",
            epochs_run=n_samples,
            max_epochs=n_samples,
            converged=True,
            train_loss_history=loss_hist,
            val_loss_history=loss_hist,
            train_acc_history=acc_hist,
            val_acc_history=acc_hist,
            weight_delta_history=delta_hist,
            neuron_activation_history=act_hist,
            activation_samples=[round(float(v), 4) for v in np.tanh(X_tr @ w + b)[:200]],
            residuals=(np.where(y_eval == high_cls, 1.0, -1.0) - eval_bip).tolist(),
            y_true=y_eval.tolist(),
            y_pred=y_pred.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=build_architecture_graph([n_features, 1], ["Input Layer", "Output Layer"], [[b]], [[[float(v)] for v in w]], feature_names=params.get("feature_names"), output_names=["y1"]),
            traces=traces,
            model_state=ModelState(method_id=self.method_id, architecture=f"{n_features}-1", params={"high_cls": high_cls, "low_cls": low_cls}, weights={"w": w.tolist(), "b": float(b)}),
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        w = np.asarray(state.weights["w"], dtype=float)
        b = float(state.weights["b"])
        scores = np.asarray(X, dtype=float) @ w + b
        return np.where(scores >= 0.0, state.params.get("high_cls", 1.0), state.params.get("low_cls", 0.0))
