"""Multilayer Perceptron (MLP) with Backpropagation model."""
from typing import Any, Dict, List, Optional
import numpy as np

from ...base.algorithm_interface import BaseJSTAlgorithm
from ...base.eval_utils import build_architecture_graph, compute_classification_metrics, compute_regression_metrics
from ...base.model_state import ModelState
from ...base.result_schema import TrainingResult
from ....calculation_engine.weight_tracker import WeightTracker
from .architecture import initialize_mlp_layers
from .backward import mlp_backward
from .forward import mlp_forward
from .loss import compute_mlp_loss
from .optimizer import MLPOptimizer
from .trace import build_mlp_trace


class MLPAlgorithm(BaseJSTAlgorithm):
    method_id = "mlp"
    method_name = "MLP (Backpropagation)"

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
            raise ValueError("MLP memerlukan target untuk pelatihan supervised.")

        lr = float(params.get("learning_rate", 0.1))
        max_epochs = int(params.get("max_epochs", 200))
        target_error = float(params.get("target_error", 0.005))
        hidden_layers = params.get("hidden_layers")
        if not hidden_layers:
            hidden_neurons = int(params.get("hidden_neurons", 5))
            hidden_layers = [hidden_neurons]
        elif isinstance(hidden_layers, int):
            hidden_layers = [hidden_layers]
        elif isinstance(hidden_layers, str):
            hidden_layers = [int(v.strip()) for v in hidden_layers.split(",") if v.strip()]

        hidden_act = str(params.get("hidden_activation", params.get("activation", "sigmoid"))).lower()
        optimizer_name = str(params.get("optimizer", "adam" if max_epochs <= 250 and len(X_train) > 10 else "sgd")).lower()
        batch_size = int(params.get("batch_size", 16 if len(X_train) > 16 else max(len(X_train), 1)))
        l2_lambda = float(params.get("l2_lambda", 0.0))
        early_stopping = bool(params.get("early_stopping", False))
        patience = int(params.get("patience", 25))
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

        y_shift = 0.0
        y_scale = 1.0
        if task_type == "classification":
            if is_multiclass:
                n_outputs = len(unique_classes)
                cls_to_idx = {c: i for i, c in enumerate(unique_classes)}
                Y_tr = np.eye(n_outputs, dtype=float)[[cls_to_idx[v] for v in y_tr_raw]]
                Y_v = np.eye(n_outputs, dtype=float)[[cls_to_idx.get(v, 0) for v in y_v_raw]]
                output_act = str(params.get("output_activation", "softmax"))
                loss_type = str(params.get("loss_type", "cross_entropy" if output_act == "softmax" else "mse"))
            else:
                n_outputs = 1
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                low_cls = unique_classes[0] if len(unique_classes) >= 2 else 0.0
                Y_tr = np.where(y_tr_raw == high_cls, 1.0, 0.0).reshape(-1, 1)
                Y_v = np.where(y_v_raw == high_cls, 1.0, 0.0).reshape(-1, 1)
                output_act = str(params.get("output_activation", "sigmoid"))
                loss_type = str(params.get("loss_type", "mse"))
        else:
            n_outputs = 1
            y_shift = float(np.mean(y_tr_raw))
            std_y = float(np.std(y_tr_raw))
            y_scale = std_y if std_y > 1e-8 else 1.0
            Y_tr = ((y_tr_raw - y_shift) / y_scale).reshape(-1, 1)
            Y_v = ((y_v_raw - y_shift) / y_scale).reshape(-1, 1)
            output_act = "linear"
            loss_type = "mse"

        layer_sizes = [n_features] + list(hidden_layers) + [n_outputs]
        weights, biases = initialize_mlp_layers(
            layer_sizes,
            hidden_activation=hidden_act,
            seed=seed,
            init_weights=params.get("init_weights"),
            init_biases=params.get("init_biases"),
        )
        optimizer = MLPOptimizer(optimizer_name=optimizer_name, learning_rate=lr)
        tracker = WeightTracker()

        train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = [], [], [], []
        first_hidden_size = hidden_layers[0]
        neuron_act_hist: Dict[str, List[float]] = {f"h{j+1}": [] for j in range(min(first_hidden_size, 8))}
        traces: List[Dict[str, Any]] = []

        rng = np.random.default_rng(seed)
        best_val_loss = float("inf")
        best_weights = [w.copy() for w in weights]
        best_biases = [b.copy() for b in biases]
        wait = 0
        converged = False
        epochs_run = 0
        last_hidden_acts: List[float] = []

        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            w_epoch_start = [w.copy() for w in weights]
            b_epoch_start = [b.copy() for b in biases]

            # Shuffle mini-batches if > 4 samples
            indices = rng.permutation(n_samples) if n_samples > 4 else np.arange(n_samples)
            for start in range(0, n_samples, max(1, batch_size)):
                batch_idx = indices[start : start + max(1, batch_size)]
                cache_b = mlp_forward(X_tr[batch_idx], weights, biases, hidden_act, output_act)
                grads_b = mlp_backward(
                    Y_tr[batch_idx],
                    cache_b,
                    weights,
                    hidden_activation=hidden_act,
                    output_activation=output_act,
                    loss_type=loss_type,
                    l2_lambda=l2_lambda,
                )
                weights, biases = optimizer.step(weights, biases, grads_b["grad_w"], grads_b["grad_b"])

            tracker.record_delta(w_epoch_start + b_epoch_start, weights + biases)

            tr_cache = mlp_forward(X_tr, weights, biases, hidden_act, output_act)
            val_cache = mlp_forward(X_v, weights, biases, hidden_act, output_act)
            tr_pred_raw = tr_cache["activations"][-1]
            val_pred_raw = val_cache["activations"][-1]

            tr_loss = compute_mlp_loss(Y_tr, tr_pred_raw, loss_type=loss_type)
            val_loss = compute_mlp_loss(Y_v, val_pred_raw, loss_type=loss_type)
            train_loss_hist.append(round(tr_loss, 6))
            val_loss_hist.append(round(val_loss, 6))

            # Record hidden layer neuron activation trajectories
            h1_acts = tr_cache["activations"][1]
            for j in range(min(first_hidden_size, 8)):
                neuron_act_hist[f"h{j+1}"].append(round(float(np.mean(h1_acts[:, j])), 4))
            last_hidden_acts = h1_acts.ravel().tolist()

            if task_type == "classification":
                if is_multiclass:
                    tr_cls = np.array([unique_classes[i] for i in np.argmax(tr_pred_raw, axis=1)])
                    val_cls = np.array([unique_classes[i] for i in np.argmax(val_pred_raw, axis=1)])
                    tr_acc = float(np.mean(tr_cls == y_tr_raw))
                    val_acc = float(np.mean(val_cls == y_v_raw))
                else:
                    tr_acc = float(np.mean((tr_pred_raw.ravel() >= 0.5).astype(float) == Y_tr.ravel()))
                    val_acc = float(np.mean((val_pred_raw.ravel() >= 0.5).astype(float) == Y_v.ravel()))
            else:
                tr_acc = max(0.0, 1.0 - tr_loss)
                val_acc = max(0.0, 1.0 - val_loss)

            train_acc_hist.append(round(tr_acc, 4))
            val_acc_hist.append(round(val_acc, 4))

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_weights = [w.copy() for w in weights]
                best_biases = [b.copy() for b in biases]
                wait = 0
            else:
                wait += 1

            converged = tr_loss <= target_error
            if epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 40) == 0 or converged or (epoch == 50):
                traces.append(
                    build_mlp_trace(
                        epoch=epoch,
                        max_epochs=max_epochs,
                        sample_index=0,
                        x_sample=X_tr[0],
                        t_sample=Y_tr[0],
                        weights_before=w_epoch_start,
                        biases_before=b_epoch_start,
                        hidden_activation=hidden_act,
                        output_activation=output_act,
                        loss_type=loss_type,
                        learning_rate=lr,
                        epoch_loss=tr_loss,
                        epoch_acc=tr_acc * 100.0,
                        converged=converged,
                        method_id=self.method_id,
                    )
                )

            if converged or (early_stopping and wait >= patience):
                break

        if early_stopping and not converged:
            weights, biases = best_weights, best_biases

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        y_eval_raw = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr_raw
        eval_cache = mlp_forward(X_eval, weights, biases, hidden_act, output_act)
        eval_out_raw = eval_cache["activations"][-1]

        if task_type == "classification":
            if is_multiclass:
                y_pred_final = np.array([unique_classes[i] for i in np.argmax(eval_out_raw, axis=1)])
                cls_to_idx = {c: i for i, c in enumerate(unique_classes)}
                Y_eval_oh = np.eye(len(unique_classes))[[cls_to_idx.get(v, 0) for v in y_eval_raw]]
                residuals = np.sum(Y_eval_oh - eval_out_raw, axis=1).tolist()
            else:
                high_cls = unique_classes[-1] if len(unique_classes) >= 2 else 1.0
                low_cls = unique_classes[0] if len(unique_classes) >= 2 else 0.0
                y_pred_bin = (eval_out_raw.ravel() >= 0.5).astype(float)
                y_pred_final = np.where(y_pred_bin == 1.0, high_cls, low_cls)
                Y_eval_bin = np.where(y_eval_raw == high_cls, 1.0, 0.0)
                residuals = (Y_eval_bin - eval_out_raw.ravel()).tolist()
            eval_out = compute_classification_metrics(y_eval_raw, y_pred_final, labels=class_labels)
        else:
            y_pred_final = eval_out_raw.ravel() * y_scale + y_shift
            residuals = (y_eval_raw - y_pred_final).tolist()
            eval_out = compute_regression_metrics(y_eval_raw, y_pred_final)

        arch_str = "-".join(str(s) for s in layer_sizes)
        layer_names = ["Input Layer"] + [f"Hidden Layer" if len(hidden_layers) == 1 else f"Hidden {i+1}" for i in range(len(hidden_layers))] + ["Output Layer"]
        sample_acts = [a[0].tolist() for a in eval_cache["activations"]] if len(X_eval) > 0 else None
        arch_graph = build_architecture_graph(
            layer_sizes=layer_sizes,
            layer_names=layer_names,
            biases=[b.tolist() for b in biases],
            weights=[w.tolist() for w in weights],
            feature_names=feature_names,
            output_names=[f"y{i+1}" for i in range(n_outputs)],
            layer_activations=sample_acts,
        )

        state = ModelState(
            method_id=self.method_id,
            architecture=arch_str,
            params={
                "hidden_activation": hidden_act,
                "output_activation": output_act,
                "task_type": task_type,
                "is_multiclass": is_multiclass,
                "classes": unique_classes,
                "low_cls": unique_classes[0] if unique_classes else 0.0,
                "high_cls": unique_classes[-1] if unique_classes else 1.0,
                "y_scale": y_scale,
                "y_shift": y_shift,
            },
            weights={
                "weights": [w.tolist() for w in weights],
                "biases": [b.tolist() for b in biases],
            },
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
            activation_samples=[round(float(v), 4) for v in last_hidden_acts[:300]],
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
        weights = [np.asarray(w, dtype=float) for w in state.weights["weights"]]
        biases = [np.asarray(b, dtype=float) for b in state.weights["biases"]]
        cache = mlp_forward(
            X,
            weights,
            biases,
            hidden_activation=state.params.get("hidden_activation", "sigmoid"),
            output_activation=state.params.get("output_activation", "sigmoid"),
        )
        out = cache["activations"][-1]
        if state.params.get("task_type") == "classification":
            if state.params.get("is_multiclass"):
                classes = state.params["classes"]
                return np.array([classes[i] for i in np.argmax(out, axis=1)])
            high_cls = state.params.get("high_cls", 1.0)
            low_cls = state.params.get("low_cls", 0.0)
            return np.where(out.ravel() >= 0.5, high_cls, low_cls)
        return out.ravel() * float(state.params.get("y_scale", 1.0)) + float(state.params.get("y_shift", 0.0))
