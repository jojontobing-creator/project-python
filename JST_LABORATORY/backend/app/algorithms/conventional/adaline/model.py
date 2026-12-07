"""Adaline model supporting classification (binary & OvR) and regression."""
from typing import Any, Dict, List, Optional
import numpy as np

from ...base.algorithm_interface import BaseJSTAlgorithm
from ...base.eval_utils import build_architecture_graph, compute_classification_metrics, compute_regression_metrics
from ...base.model_state import ModelState
from ...base.result_schema import TrainingResult
from ....calculation_engine.weight_tracker import WeightTracker
from .gradient import adaline_forward_and_error
from .trace import build_adaline_trace
from .update import adaline_update


class AdalineAlgorithm(BaseJSTAlgorithm):
    method_id = "adaline"
    method_name = "Adaline"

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
            raise ValueError("Adaline memerlukan kolom target untuk pelatihan supervised.")

        lr = float(params.get("learning_rate", 0.05))
        max_epochs = int(params.get("max_epochs", 150))
        target_error = float(params.get("target_error", 0.01))
        batch_mode = bool(params.get("batch_mode", False))
        task_type = str(params.get("task_type", "classification")).lower()
        seed = int(params.get("random_seed", 42))
        feature_names = params.get("feature_names")
        class_labels = params.get("class_labels")
        init_weights = params.get("init_weights")
        init_bias = params.get("init_bias")

        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        n_samples, n_features = X_tr.shape

        unique_classes = sorted(set(y_tr.tolist())) if task_type == "classification" else []
        is_multiclass = task_type == "classification" and len(unique_classes) > 2

        rng = np.random.default_rng(seed)
        X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
        y_v = np.asarray(y_val, dtype=float).ravel() if y_val is not None and len(y_val) else y_tr

        if not is_multiclass:
            # Binary classification or Regression
            if task_type == "classification" and len(unique_classes) == 2:
                low_cls, high_cls = unique_classes[0], unique_classes[-1]
                # If already {-1, 1} keep bipolar, else map {0, 1} -> {-1, 1} or {0, 1}
                use_bipolar = set(unique_classes) == {-1.0, 1.0}
                neg_v = -1.0 if use_bipolar else 0.0
                pos_v = 1.0
                threshold = 0.0 if use_bipolar else 0.5
                y_fit = np.where(y_tr == high_cls, pos_v, neg_v)
                y_v_fit = np.where(y_v == high_cls, pos_v, neg_v)
            else:
                low_cls, high_cls, neg_v, pos_v, threshold = 0.0, 1.0, 0.0, 1.0, 0.5
                y_fit = y_tr
                y_v_fit = y_v

            # Scale target if regression with large range to prevent gradient blowup
            y_scale = 1.0
            y_shift = 0.0
            if task_type == "regression":
                y_shift = float(np.mean(y_fit))
                std_y = float(np.std(y_fit))
                y_scale = std_y if std_y > 1e-8 else 1.0
                y_fit_scaled = (y_fit - y_shift) / y_scale
                y_v_scaled = (y_v_fit - y_shift) / y_scale
            else:
                y_fit_scaled = y_fit
                y_v_scaled = y_v_fit

            # Ensure LMS stability bound: eff_lr <= 0.5 / max(||x||^2 + 1)
            max_sq_norm = float(np.max(np.sum(X_tr ** 2, axis=1) + 1.0)) if n_samples > 0 else 1.0
            eff_lr = min(lr, 0.5 / max(max_sq_norm, 1.0)) if (max_epochs > 1 and max_sq_norm * lr > 0.8) else lr

            w = np.asarray(init_weights, dtype=float).copy() if init_weights is not None else rng.uniform(-0.1, 0.1, size=n_features)
            b = float(init_bias) if init_bias is not None else 0.0

            tracker = WeightTracker()
            train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = [], [], [], []
            neuron_act_hist: Dict[str, List[float]] = {"y1": []}
            traces: List[Dict[str, Any]] = []
            converged = False
            epochs_run = 0

            for epoch in range(1, max_epochs + 1):
                epochs_run = epoch
                w_epoch_start, b_epoch_start = w.copy(), b
                saved_sample = None

                if batch_mode:
                    y_outs = X_tr @ w + b
                    errs = y_fit_scaled - y_outs
                    w0, b0 = w.copy(), b
                    w = w + (eff_lr / n_samples) * (X_tr.T @ errs)
                    b = b + (eff_lr / n_samples) * float(np.sum(errs))
                    s0_loss = 0.5 * float(errs[0] ** 2)
                    saved_sample = (0, X_tr[0], float(y_fit_scaled[0]), w0, b0, float(y_outs[0]), float(errs[0]), s0_loss, w.copy(), b)
                else:
                    for idx in range(n_samples):
                        x_i = X_tr[idx]
                        t_i = float(y_fit_scaled[idx])
                        w0, b0 = w.copy(), b
                        y_out, err, s_loss = adaline_forward_and_error(x_i, w, b, t_i)
                        w, b = adaline_update(x_i, w, b, err, learning_rate=eff_lr)
                        if idx == 0:
                            saved_sample = (idx, x_i, t_i, w0, b0, y_out, err, s_loss, w.copy(), b)

                tracker.record_delta([w_epoch_start, np.array([b_epoch_start])], [w, np.array([b])])
                tr_out = X_tr @ w + b
                val_out = X_v @ w + b
                tr_mse = float(np.mean(0.5 * (y_fit_scaled - tr_out) ** 2))
                val_mse = float(np.mean(0.5 * (y_v_scaled - val_out) ** 2))
                train_loss_hist.append(round(tr_mse, 6))
                val_loss_hist.append(round(val_mse, 6))
                neuron_act_hist["y1"].append(round(float(np.mean(tr_out)), 4))

                if task_type == "classification":
                    tr_pred_bin = np.where(tr_out >= threshold, pos_v, neg_v)
                    val_pred_bin = np.where(val_out >= threshold, pos_v, neg_v)
                    tr_acc = float(np.mean(tr_pred_bin == y_fit))
                    val_acc = float(np.mean(val_pred_bin == y_v_fit))
                else:
                    tr_acc = max(0.0, 1.0 - tr_mse)
                    val_acc = max(0.0, 1.0 - val_mse)

                train_acc_hist.append(round(tr_acc, 4))
                val_acc_hist.append(round(val_acc, 4))
                converged = tr_mse <= target_error

                if saved_sample is not None and (epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 40) == 0 or converged):
                    s_idx, sx, st, sw0, sb0, sy, serr, sloss, sw1, sb1 = saved_sample
                    traces.append(
                        build_adaline_trace(
                            epoch=epoch,
                            max_epochs=max_epochs,
                            sample_index=s_idx,
                            x=sx,
                            target=st,
                            w_old=sw0,
                            b_old=sb0,
                            y_out=sy,
                            error=serr,
                            sample_loss=sloss,
                            w_new=sw1,
                            b_new=sb1,
                            learning_rate=eff_lr,
                            epoch_mse=tr_mse,
                            accuracy=tr_acc * 100.0,
                            converged=converged,
                        )
                    )
                if converged:
                    break

            X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
            y_eval = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
            raw_eval_out = X_eval @ w + b
            if task_type == "classification" and len(unique_classes) == 2:
                y_pred_bin = np.where(raw_eval_out >= threshold, pos_v, neg_v)
                y_pred_final = np.where(y_pred_bin == pos_v, high_cls, low_cls)
                residuals = (np.where(y_eval == high_cls, pos_v, neg_v) - raw_eval_out).tolist()
                eval_out = compute_classification_metrics(y_eval, y_pred_final, labels=class_labels)
            else:
                y_pred_final = raw_eval_out * y_scale + y_shift
                residuals = (y_eval - y_pred_final).tolist()
                eval_out = compute_regression_metrics(y_eval, y_pred_final)

            last_acts = (X_tr @ w + b).tolist()
            arch_str = f"{n_features}-1"
            arch_graph = build_architecture_graph(
                [n_features, 1],
                ["Input Layer", "Output Layer"],
                [[b]],
                [[[float(wi)] for wi in w]],
                feature_names=feature_names,
                output_names=["y1"],
            )
            state = ModelState(
                method_id=self.method_id,
                architecture=arch_str,
                params={
                    "learning_rate": lr,
                    "task_type": task_type,
                    "threshold": threshold,
                    "low_cls": low_cls,
                    "high_cls": high_cls,
                    "pos_v": pos_v,
                    "neg_v": neg_v,
                    "y_scale": y_scale,
                    "y_shift": y_shift,
                    "is_multiclass": False,
                },
                weights={"w": w.tolist(), "b": float(b)},
            )
        else:
            # Multi-class Adaline (One-vs-Rest linear units)
            n_cls = len(unique_classes)
            W = rng.uniform(-0.1, 0.1, size=(n_features, n_cls))
            B = np.zeros(n_cls, dtype=float)
            Y_oh = np.array([[1.0 if y_tr[i] == cls else -1.0 for cls in unique_classes] for i in range(n_samples)])
            Y_v_oh = np.array([[1.0 if y_v[i] == cls else -1.0 for cls in unique_classes] for i in range(len(X_v))])

            tracker = WeightTracker()
            train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = [], [], [], []
            neuron_act_hist = {f"y{k+1}": [] for k in range(n_cls)}
            traces = []
            converged = False
            epochs_run = 0

            max_sq_norm = float(np.max(np.sum(X_tr ** 2, axis=1) + 1.0)) if n_samples > 0 else 1.0
            eff_lr = min(lr, 0.5 / max(max_sq_norm, 1.0)) if (max_epochs > 1 and max_sq_norm * lr > 0.8) else lr

            for epoch in range(1, max_epochs + 1):
                epochs_run = epoch
                W0, B0 = W.copy(), B.copy()
                for idx in range(n_samples):
                    x_i = X_tr[idx]
                    y_out = x_i @ W + B
                    errs = Y_oh[idx] - y_out
                    W = W + eff_lr * np.outer(x_i, errs)
                    B = B + eff_lr * errs
                tracker.record_delta([W0, B0], [W, B])

                tr_scores = X_tr @ W + B
                val_scores = X_v @ W + B
                tr_mse = float(np.mean(0.5 * (Y_oh - tr_scores) ** 2))
                val_mse = float(np.mean(0.5 * (Y_v_oh - val_scores) ** 2))
                tr_pred = np.array([unique_classes[i] for i in np.argmax(tr_scores, axis=1)])
                val_pred = np.array([unique_classes[i] for i in np.argmax(val_scores, axis=1)])
                tr_acc = float(np.mean(tr_pred == y_tr))
                val_acc = float(np.mean(val_pred == y_v))

                train_loss_hist.append(round(tr_mse, 6))
                val_loss_hist.append(round(val_mse, 6))
                train_acc_hist.append(round(tr_acc, 4))
                val_acc_hist.append(round(val_acc, 4))
                for c_idx in range(n_cls):
                    neuron_act_hist[f"y{c_idx+1}"].append(round(float(np.mean(tr_scores[:, c_idx])), 4))

                converged = tr_mse <= target_error
                if epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 30) == 0 or converged:
                    y0 = float(X_tr[0] @ W[:, 0] + B[0])
                    err0 = float(Y_oh[0, 0] - y0)
                    traces.append(
                        build_adaline_trace(
                            epoch=epoch,
                            max_epochs=max_epochs,
                            sample_index=0,
                            x=X_tr[0],
                            target=float(Y_oh[0, 0]),
                            w_old=W[:, 0],
                            b_old=B[0],
                            y_out=y0,
                            error=err0,
                            sample_loss=0.5 * err0 ** 2,
                            w_new=W[:, 0],
                            b_new=B[0],
                            learning_rate=lr,
                            epoch_mse=tr_mse,
                            accuracy=tr_acc * 100.0,
                            converged=converged,
                        )
                    )
                if converged:
                    break

            X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
            y_eval = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
            eval_scores = X_eval @ W + B
            y_pred_final = np.array([unique_classes[i] for i in np.argmax(eval_scores, axis=1)])
            residuals = (y_eval - y_pred_final).tolist()
            eval_out = compute_classification_metrics(y_eval, y_pred_final, labels=class_labels)
            last_acts = tr_scores[:, 0].tolist()
            arch_str = f"{n_features}-{n_cls}"
            arch_graph = build_architecture_graph(
                [n_features, n_cls],
                ["Input Layer", "Output Layer"],
                [B.tolist()],
                [W.tolist()],
                feature_names=feature_names,
                output_names=[f"y{i+1}" for i in range(n_cls)],
            )
            state = ModelState(
                method_id=self.method_id,
                architecture=arch_str,
                params={"learning_rate": lr, "task_type": task_type, "classes": unique_classes, "is_multiclass": True},
                weights={"W": W.tolist(), "B": B.tolist()},
            )

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type=task_type,
            architecture=arch_str,
            epochs_run=epochs_run,
            max_epochs=max_epochs,
            converged=converged,
            train_loss_history=train_loss_hist,
            val_loss_history=val_loss_hist,
            train_acc_history=train_acc_hist,
            val_acc_history=val_acc_hist,
            weight_delta_history=tracker.delta_history,
            neuron_activation_history=neuron_act_hist,
            activation_samples=[round(float(v), 4) for v in last_acts[:200]],
            residuals=[round(float(r), 4) for r in residuals[:200]],
            y_true=y_eval.tolist(),
            y_pred=y_pred_final.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=arch_graph,
            traces=traces,
            model_state=state,
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if state.params.get("is_multiclass"):
            W = np.asarray(state.weights["W"], dtype=float)
            B = np.asarray(state.weights["B"], dtype=float)
            classes = state.params["classes"]
            return np.array([classes[i] for i in np.argmax(X_arr @ W + B, axis=1)])
        w = np.asarray(state.weights["w"], dtype=float)
        b = float(state.weights["b"])
        out = X_arr @ w + b
        if state.params.get("task_type") == "classification":
            threshold = float(state.params.get("threshold", 0.5))
            high_cls = state.params.get("high_cls", 1.0)
            low_cls = state.params.get("low_cls", 0.0)
            return np.where(out >= threshold, high_cls, low_cls)
        return out * float(state.params.get("y_scale", 1.0)) + float(state.params.get("y_shift", 0.0))
