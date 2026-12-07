"""Extreme Learning Machine (ELM) with random hidden weights and analytical pseudoinverse output weights."""
from typing import Any, Optional
import numpy as np

from ..base.algorithm_interface import BaseJSTAlgorithm
from ..base.eval_utils import build_architecture_graph, compute_classification_metrics, compute_regression_metrics
from ..base.model_state import ModelState
from ..base.result_schema import TrainingResult
from ...calculation_engine.activation_engine import sigmoid
from ...calculation_engine.matrix_engine import solve_ridge_least_squares
from ...calculation_engine.precision_handler import fmt_num
from ...calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail


class ELMAlgorithm(BaseJSTAlgorithm):
    method_id = "elm"
    method_name = "Extreme Learning Machine (ELM)"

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
            raise ValueError("ELM memerlukan kolom target.")
        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        n_samples, n_features = X_tr.shape
        hidden_neurons = int(params.get("hidden_neurons", 15))
        ridge_lambda = float(params.get("ridge_lambda", 1e-3))
        task_type = str(params.get("task_type", "classification")).lower()
        seed = int(params.get("random_seed", 42))

        rng = np.random.default_rng(seed)
        W_in = rng.normal(0.0, 1.0, size=(n_features, hidden_neurons))
        b_in = rng.normal(0.0, 0.5, size=hidden_neurons)

        unique_classes = sorted(set(y_tr.tolist())) if task_type == "classification" else []
        is_multiclass = task_type == "classification" and len(unique_classes) > 2

        y_shift, y_scale = 0.0, 1.0
        if task_type == "classification":
            if is_multiclass:
                n_out = len(unique_classes)
                cls_map = {c: i for i, c in enumerate(unique_classes)}
                Y_tr = np.eye(n_out)[[cls_map[v] for v in y_tr]]
            else:
                n_out = 1
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                Y_tr = np.where(y_tr == high_cls, 1.0, 0.0).reshape(-1, 1)
        else:
            n_out = 1
            y_shift = float(np.mean(y_tr))
            std_y = float(np.std(y_tr))
            y_scale = std_y if std_y > 1e-8 else 1.0
            Y_tr = ((y_tr - y_shift) / y_scale).reshape(-1, 1)

        H_tr = sigmoid(X_tr @ W_in + b_in)
        H_aug = np.hstack([H_tr, np.ones((n_samples, 1))])
        solved = solve_ridge_least_squares(H_aug, Y_tr, lam=ridge_lambda)
        beta = solved[:-1, :]
        bias_out = solved[-1, :]

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        y_eval = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
        H_eval = sigmoid(X_eval @ W_in + b_in)
        raw_eval = H_eval @ beta + bias_out

        if task_type == "classification":
            if is_multiclass:
                y_pred = np.array([unique_classes[i] for i in np.argmax(raw_eval, axis=1)])
                residuals = [0.0 if a == b else 1.0 for a, b in zip(y_eval, y_pred)]
            else:
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                low_cls = unique_classes[0] if len(unique_classes) >= 2 else 0.0
                y_pred = np.where(raw_eval.ravel() >= 0.5, high_cls, low_cls)
                residuals = (np.where(y_eval == high_cls, 1.0, 0.0) - raw_eval.ravel()).tolist()
            eval_out = compute_classification_metrics(y_eval, y_pred, labels=params.get("class_labels"))
        else:
            y_pred = raw_eval.ravel() * y_scale + y_shift
            residuals = (y_eval - y_pred).tolist()
            eval_out = compute_regression_metrics(y_eval, y_pred)

        tr_raw = H_tr @ beta + bias_out
        tr_loss = float(0.5 * np.mean(np.sum((Y_tr - tr_raw) ** 2, axis=1)))
        acc_val = eval_out["metrics"].get("accuracy", 0.0)

        traces = [
            build_epoch_trace(
                epoch=1,
                max_epochs=1,
                sample_index=0,
                sample_name="Sampel #1",
                inputs=X_tr[0].tolist(),
                target=float(y_tr[0]),
                steps=[
                    {"step_no": 1, "title": "Proyeksi Acak Hidden Layer", "description": "Menghitung H = σ(X · W_in + b_in) tanpa backpropagation.", "formula_latex": r"H = \sigma(X W_{\text{in}} + b_{\text{in}})", "substitution_text": f"Dimensi H = {n_samples}×{hidden_neurons}", "result": fmt_num(float(H_tr[0, 0]))},
                    {"step_no": 2, "title": "Solusi Analitik Moore-Penrose (β)", "description": "Menentukan bobot output β secara analitik dalam satu langkah.", "formula_latex": r"\beta = (H^T H + \lambda I)^{-1} H^T T", "substitution_text": f"Loss = {fmt_num(tr_loss)}", "result": f"{acc_val}%"},
                ],
                neurons=[
                    build_neuron_detail(
                        neuron_id=f"h{j+1}",
                        layer="hidden",
                        label=f"h{j+1} (ELM Hidden)",
                        net_input=float((X_tr[0] @ W_in[:, j]) + b_in[j]),
                        activation=float(H_tr[0, j]),
                        activation_name="Sigmoid",
                        formula_latex=r"h_j = \sigma(x \cdot w_j + b_j)",
                        substitution=f"h{j+1} = {fmt_num(float(H_tr[0, j]))}",
                        weights_before=W_in[:, j].tolist(),
                        weights_after=W_in[:, j].tolist(),
                        bias_before=float(b_in[j]),
                        bias_after=float(b_in[j]),
                    )
                    for j in range(min(hidden_neurons, 6))
                ],
                weight_table=[{"from_to": f"Input → h{j+1}", "weights": [round(float(v), 4) for v in W_in[:, j]], "bias": round(float(b_in[j]), 4)} for j in range(min(hidden_neurons, 5))],
                loss=tr_loss,
                accuracy=acc_val,
                converged=True,
                method_id="elm",
            )
        ]

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type=task_type,
            architecture=f"{n_features}-{hidden_neurons}-{n_out}",
            epochs_run=1,
            max_epochs=1,
            converged=True,
            train_loss_history=[round(tr_loss, 6)],
            val_loss_history=[round(tr_loss, 6)],
            train_acc_history=[round(acc_val / 100.0, 4)],
            val_acc_history=[round(acc_val / 100.0, 4)],
            weight_delta_history=[0.0],
            neuron_activation_history={f"h{j+1}": [round(float(np.mean(H_tr[:, j])), 4)] for j in range(min(hidden_neurons, 6))},
            activation_samples=[round(float(v), 4) for v in H_tr.ravel()[:200]],
            residuals=[round(float(r), 4) for r in residuals[:200]],
            y_true=y_eval.tolist(),
            y_pred=y_pred.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=build_architecture_graph([n_features, hidden_neurons, n_out], ["Input", "Random Hidden", "Output"], [b_in.tolist(), bias_out.tolist()], [W_in.tolist(), beta.tolist()]),
            traces=traces,
            model_state=ModelState(
                method_id=self.method_id,
                architecture=f"{n_features}-{hidden_neurons}-{n_out}",
                params={"task_type": task_type, "is_multiclass": is_multiclass, "classes": unique_classes, "high_cls": unique_classes[-1] if unique_classes else 1.0, "low_cls": unique_classes[0] if unique_classes else 0.0, "y_scale": y_scale, "y_shift": y_shift},
                weights={"W_in": W_in.tolist(), "b_in": b_in.tolist(), "beta": beta.tolist(), "bias_out": bias_out.tolist()},
            ),
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        W_in = np.asarray(state.weights["W_in"], dtype=float)
        b_in = np.asarray(state.weights["b_in"], dtype=float)
        beta = np.asarray(state.weights["beta"], dtype=float)
        bias_out = np.asarray(state.weights["bias_out"], dtype=float)
        H = sigmoid(np.asarray(X, dtype=float) @ W_in + b_in)
        out = H @ beta + bias_out
        if state.params.get("task_type") == "classification":
            if state.params.get("is_multiclass"):
                classes = state.params["classes"]
                return np.array([classes[i] for i in np.argmax(out, axis=1)])
            return np.where(out.ravel() >= 0.5, state.params.get("high_cls", 1.0), state.params.get("low_cls", 0.0))
        return out.ravel() * float(state.params.get("y_scale", 1.0)) + float(state.params.get("y_shift", 0.0))
