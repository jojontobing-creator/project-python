"""Radial Basis Function Network (RBFN) model."""
from typing import Any, Dict, List, Optional
import numpy as np

from ...base.algorithm_interface import BaseJSTAlgorithm
from ...base.eval_utils import build_architecture_graph, compute_classification_metrics, compute_regression_metrics
from ...base.model_state import ModelState
from ...base.result_schema import TrainingResult
from .centers import select_centers
from .gaussian import compute_sigmas, rbf_activations
from .output_weights import estimate_output_weights
from .trace import build_rbfn_trace


class RBFNAlgorithm(BaseJSTAlgorithm):
    method_id = "rbfn"
    method_name = "RBFN"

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
            raise ValueError("RBFN memerlukan target untuk estimasi bobot output.")

        num_centers = int(params.get("num_centers", params.get("hidden_neurons", 8)))
        sigma_val = params.get("sigma")
        ridge_lambda = float(params.get("ridge_lambda", 1e-4))
        center_method = str(params.get("center_method", "kmeans")).lower()
        task_type = str(params.get("task_type", "classification")).lower()
        seed = int(params.get("random_seed", 42))
        feature_names = params.get("feature_names")
        class_labels = params.get("class_labels")

        X_tr = np.asarray(X_train, dtype=float)
        y_tr_raw = np.asarray(y_train, dtype=float).ravel()
        n_samples, n_features = X_tr.shape

        X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
        y_v_raw = np.asarray(y_val, dtype=float).ravel() if y_val is not None and len(y_val) else y_tr_raw

        unique_classes = sorted(set(y_tr_raw.tolist())) if task_type == "classification" else []
        is_multiclass = task_type == "classification" and len(unique_classes) > 2

        y_shift, y_scale = 0.0, 1.0
        if task_type == "classification":
            if is_multiclass:
                n_outputs = len(unique_classes)
                cls_to_idx = {c: i for i, c in enumerate(unique_classes)}
                Y_tr = np.eye(n_outputs, dtype=float)[[cls_to_idx[v] for v in y_tr_raw]]
                Y_v = np.eye(n_outputs, dtype=float)[[cls_to_idx.get(v, 0) for v in y_v_raw]]
            else:
                n_outputs = 1
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                Y_tr = np.where(y_tr_raw == high_cls, 1.0, 0.0).reshape(-1, 1)
                Y_v = np.where(y_v_raw == high_cls, 1.0, 0.0).reshape(-1, 1)
        else:
            n_outputs = 1
            y_shift = float(np.mean(y_tr_raw))
            std_y = float(np.std(y_tr_raw))
            y_scale = std_y if std_y > 1e-8 else 1.0
            Y_tr = ((y_tr_raw - y_shift) / y_scale).reshape(-1, 1)
            Y_v = ((y_v_raw - y_shift) / y_scale).reshape(-1, 1)

        k_actual = min(max(1, num_centers), n_samples)
        centers = select_centers(
            X_tr,
            num_centers=k_actual,
            method=center_method,
            seed=seed,
            explicit_centers=params.get("centers"),
        )
        sigmas = compute_sigmas(centers, manual_sigma=float(sigma_val) if sigma_val else None)

        Phi_tr, sq_tr = rbf_activations(X_tr, centers, sigmas, add_bias=True)
        Phi_v, _ = rbf_activations(X_v, centers, sigmas, add_bias=True)

        # Also support progressive K-evaluation curve for visual comparison + exact final least squares
        beta, bias_out = estimate_output_weights(Phi_tr, Y_tr, ridge_lambda=ridge_lambda)

        tr_pred_raw = Phi_tr[:, :-1] @ beta + bias_out
        val_pred_raw = Phi_v[:, :-1] @ beta + bias_out
        tr_loss = float(0.5 * np.mean(np.sum((Y_tr - tr_pred_raw) ** 2, axis=1)))
        val_loss = float(0.5 * np.mean(np.sum((Y_v - val_pred_raw) ** 2, axis=1)))

        if task_type == "classification":
            if is_multiclass:
                tr_acc = float(np.mean(np.array([unique_classes[i] for i in np.argmax(tr_pred_raw, axis=1)]) == y_tr_raw))
                val_acc = float(np.mean(np.array([unique_classes[i] for i in np.argmax(val_pred_raw, axis=1)]) == y_v_raw))
            else:
                tr_acc = float(np.mean((tr_pred_raw.ravel() >= 0.5).astype(float) == Y_tr.ravel()))
                val_acc = float(np.mean((val_pred_raw.ravel() >= 0.5).astype(float) == Y_v.ravel()))
        else:
            tr_acc = max(0.0, 1.0 - tr_loss)
            val_acc = max(0.0, 1.0 - val_loss)

        # Simulate center-growth progression across steps 1..k_actual for rich loss/acc curves
        train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist, delta_hist = [], [], [], [], []
        neuron_act_hist: Dict[str, List[float]] = {f"h{j+1}": [] for j in range(min(k_actual, 8))}
        prev_beta = np.zeros_like(beta)
        for step_k in range(1, k_actual + 1):
            Phi_sub = np.hstack([Phi_tr[:, :step_k], np.ones((n_samples, 1))])
            Phi_v_sub = np.hstack([Phi_v[:, :step_k], np.ones((len(X_v), 1))])
            b_sub, bias_sub = estimate_output_weights(Phi_sub, Y_tr, ridge_lambda=ridge_lambda)
            p_tr = Phi_sub[:, :-1] @ b_sub + bias_sub
            p_v = Phi_v_sub[:, :-1] @ b_sub + bias_sub
            l_tr = float(0.5 * np.mean(np.sum((Y_tr - p_tr) ** 2, axis=1)))
            l_v = float(0.5 * np.mean(np.sum((Y_v - p_v) ** 2, axis=1)))
            train_loss_hist.append(round(l_tr, 6))
            val_loss_hist.append(round(l_v, 6))
            if task_type == "classification":
                if is_multiclass:
                    a_tr = float(np.mean(np.array([unique_classes[i] for i in np.argmax(p_tr, axis=1)]) == y_tr_raw))
                    a_v = float(np.mean(np.array([unique_classes[i] for i in np.argmax(p_v, axis=1)]) == y_v_raw))
                else:
                    a_tr = float(np.mean((p_tr.ravel() >= 0.5).astype(float) == Y_tr.ravel()))
                    a_v = float(np.mean((p_v.ravel() >= 0.5).astype(float) == Y_v.ravel()))
            else:
                a_tr, a_v = max(0.0, 1.0 - l_tr), max(0.0, 1.0 - l_v)
            train_acc_hist.append(round(a_tr, 4))
            val_acc_hist.append(round(a_v, 4))

            curr_b_pad = np.zeros_like(beta)
            curr_b_pad[:step_k, :] = b_sub
            delta_hist.append(round(float(np.mean(np.abs(curr_b_pad - prev_beta))), 6))
            prev_beta = curr_b_pad

            for j in range(min(k_actual, 8)):
                neuron_act_hist[f"h{j+1}"].append(round(float(np.mean(Phi_tr[:, j])) if j < step_k else 0.0, 4))

        traces = [
            build_rbfn_trace(
                epoch=1,
                max_epochs=1,
                sample_index=0,
                x=X_tr[0],
                target=Y_tr[0] if n_outputs > 1 else float(Y_tr[0, 0]),
                centers=centers,
                sigmas=sigmas,
                sq_dists=sq_tr[0],
                phi_vec=Phi_tr[0, :-1],
                beta=beta,
                bias_out=bias_out,
                y_pred=tr_pred_raw[0],
                loss=tr_loss,
                accuracy=tr_acc * 100.0,
                converged=True,
            )
        ]

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        y_eval_raw = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr_raw
        Phi_eval, _ = rbf_activations(X_eval, centers, sigmas, add_bias=False)
        eval_raw = Phi_eval @ beta + bias_out

        if task_type == "classification":
            if is_multiclass:
                y_pred_final = np.array([unique_classes[i] for i in np.argmax(eval_raw, axis=1)])
                cls_to_idx = {c: i for i, c in enumerate(unique_classes)}
                Y_eval_oh = np.eye(len(unique_classes))[[cls_to_idx.get(v, 0) for v in y_eval_raw]]
                residuals = np.sum(Y_eval_oh - eval_raw, axis=1).tolist()
            else:
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                low_cls = unique_classes[0] if len(unique_classes) >= 2 else 0.0
                y_pred_final = np.where(eval_raw.ravel() >= 0.5, high_cls, low_cls)
                Y_eval_bin = np.where(y_eval_raw == high_cls, 1.0, 0.0)
                residuals = (Y_eval_bin - eval_raw.ravel()).tolist()
            eval_out = compute_classification_metrics(y_eval_raw, y_pred_final, labels=class_labels)
        else:
            y_pred_final = eval_raw.ravel() * y_scale + y_shift
            residuals = (y_eval_raw - y_pred_final).tolist()
            eval_out = compute_regression_metrics(y_eval_raw, y_pred_final)

        arch_str = f"{n_features}-{k_actual}-{n_outputs}"
        arch_graph = build_architecture_graph(
            layer_sizes=[n_features, k_actual, n_outputs],
            layer_names=["Input Layer", "RBF Hidden Layer", "Output Layer"],
            biases=[sigmas.tolist(), bias_out.tolist()],
            weights=[centers.T.tolist(), beta.tolist()],
            feature_names=feature_names,
            output_names=[f"y{i+1}" for i in range(n_outputs)],
            layer_activations=[X_tr[0].tolist(), Phi_tr[0, :-1].tolist(), tr_pred_raw[0].tolist()],
        )

        state = ModelState(
            method_id=self.method_id,
            architecture=arch_str,
            params={
                "task_type": task_type,
                "is_multiclass": is_multiclass,
                "classes": unique_classes,
                "low_cls": unique_classes[0] if unique_classes else 0.0,
                "high_cls": unique_classes[-1] if unique_classes else 1.0,
                "y_scale": y_scale,
                "y_shift": y_shift,
            },
            weights={
                "centers": centers.tolist(),
                "sigmas": sigmas.tolist(),
                "beta": beta.tolist(),
                "bias_out": bias_out.tolist(),
            },
        )

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type=task_type,
            architecture=arch_str,
            epochs_run=k_actual,
            max_epochs=k_actual,
            converged=True,
            train_loss_history=train_loss_hist,
            val_loss_history=val_loss_hist,
            train_acc_history=train_acc_hist,
            val_acc_history=val_acc_hist,
            weight_delta_history=delta_hist,
            neuron_activation_history=neuron_act_hist,
            activation_samples=[round(float(v), 4) for v in Phi_tr[:, :-1].ravel()[:300]],
            residuals=[round(float(r), 4) for r in residuals[:300]],
            y_true=y_eval_raw.tolist(),
            y_pred=y_pred_final.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=arch_graph,
            traces=traces,
            model_state=state,
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        centers = np.asarray(state.weights["centers"], dtype=float)
        sigmas = np.asarray(state.weights["sigmas"], dtype=float)
        beta = np.asarray(state.weights["beta"], dtype=float)
        bias_out = np.asarray(state.weights["bias_out"], dtype=float)
        Phi, _ = rbf_activations(X, centers, sigmas, add_bias=False)
        out = Phi @ beta + bias_out
        if state.params.get("task_type") == "classification":
            if state.params.get("is_multiclass"):
                classes = state.params["classes"]
                return np.array([classes[i] for i in np.argmax(out, axis=1)])
            return np.where(out.ravel() >= 0.5, state.params.get("high_cls", 1.0), state.params.get("low_cls", 0.0))
        return out.ravel() * float(state.params.get("y_scale", 1.0)) + float(state.params.get("y_shift", 0.0))
