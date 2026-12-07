"""Perceptron model supporting binary, bipolar, and multi-class One-vs-Rest."""
from typing import Any, Dict, List, Optional
import numpy as np

from ...base.algorithm_interface import BaseJSTAlgorithm
from ...base.eval_utils import build_architecture_graph, compute_classification_metrics
from ...base.model_state import ModelState
from ...base.result_schema import TrainingResult
from ....calculation_engine.weight_tracker import WeightTracker
from .forward import perceptron_forward
from .trace import build_perceptron_trace
from .update import perceptron_update


class PerceptronAlgorithm(BaseJSTAlgorithm):
    method_id = "perceptron"
    method_name = "Perceptron"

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
            raise ValueError("Perceptron memerlukan kolom target untuk pelatihan supervised.")
        if str(params.get("task_type", "classification")).lower() == "regression":
            raise ValueError("Metode Perceptron hanya mendukung tugas klasifikasi (target kelas diskrit), bukan regresi kontinu. Gunakan Adaline, MLP, atau RBFN untuk regresi.")

        lr = float(params.get("learning_rate", 0.1))
        max_epochs = int(params.get("max_epochs", 100))
        threshold = float(params.get("threshold", 0.0))
        bipolar = bool(params.get("bipolar", False))
        seed = int(params.get("random_seed", 42))
        feature_names = params.get("feature_names")
        class_labels = params.get("class_labels")
        init_weights = params.get("init_weights")
        init_bias = params.get("init_bias")

        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        n_samples, n_features = X_tr.shape

        unique_classes = sorted(set(y_tr.tolist()))
        is_multiclass = len(unique_classes) > 2

        rng = np.random.default_rng(seed)
        if not is_multiclass:
            # Map binary labels cleanly to {0, 1} or {-1, 1}
            neg_val = -1.0 if bipolar else 0.0
            pos_val = 1.0
            low_cls, high_cls = unique_classes[0], unique_classes[-1]
            y_bin = np.where(y_tr == high_cls, pos_val, neg_val) if len(unique_classes) == 2 else y_tr

            if init_weights is not None:
                w = np.asarray(init_weights, dtype=float).copy()
            else:
                w = np.zeros(n_features, dtype=float) if seed == 0 else rng.uniform(-0.2, 0.2, size=n_features)
            b = float(init_bias) if init_bias is not None else 0.0

            tracker = WeightTracker()
            train_loss_hist: List[float] = []
            val_loss_hist: List[float] = []
            train_acc_hist: List[float] = []
            val_acc_hist: List[float] = []
            neuron_act_hist: Dict[str, List[float]] = {"y1": []}
            traces: List[Dict[str, Any]] = []
            last_activations: List[float] = []
            converged = False
            epochs_run = 0

            X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
            y_v_raw = np.asarray(y_val, dtype=float).ravel() if y_val is not None and len(y_val) else y_tr
            y_v_bin = np.where(y_v_raw == high_cls, pos_val, neg_val) if len(unique_classes) == 2 else y_v_raw

            for epoch in range(1, max_epochs + 1):
                epochs_run = epoch
                w_epoch_start = w.copy()
                b_epoch_start = b
                errors_count = 0
                epoch_sq_err = 0.0
                sample_acts = []
                saved_trace_for_epoch = None

                for idx in range(n_samples):
                    x_i = X_tr[idx]
                    t_i = float(y_bin[idx])
                    w_before = w.copy()
                    b_before = b

                    net, y_hat = perceptron_forward(x_i, w, b, threshold=threshold, bipolar=bipolar)
                    w, b, err = perceptron_update(x_i, w, b, t_i, y_hat, learning_rate=lr)
                    if err != 0.0:
                        errors_count += 1
                    epoch_sq_err += err ** 2
                    sample_acts.append(y_hat)

                    # Store trace for first sample of sampled epochs (keep DB fast and crisp)
                    if idx == 0 and (epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 40) == 0 or errors_count == 0):
                        saved_trace_for_epoch = (idx, x_i, t_i, w_before, b_before, net, y_hat, err, w.copy(), b)

                tracker.record_delta([w_epoch_start, np.array([b_epoch_start])], [w, np.array([b])])
                tr_preds = np.array([perceptron_forward(x, w, b, threshold, bipolar)[1] for x in X_tr])
                val_preds = np.array([perceptron_forward(x, w, b, threshold, bipolar)[1] for x in X_v])

                tr_loss = float(np.mean((y_bin - tr_preds) ** 2))
                val_loss = float(np.mean((y_v_bin - val_preds) ** 2))
                tr_acc = float(np.mean(tr_preds == y_bin))
                val_acc = float(np.mean(val_preds == y_v_bin))

                train_loss_hist.append(round(tr_loss, 6))
                val_loss_hist.append(round(val_loss, 6))
                train_acc_hist.append(round(tr_acc, 4))
                val_acc_hist.append(round(val_acc, 4))
                neuron_act_hist["y1"].append(round(float(np.mean(sample_acts)), 4))
                last_activations = sample_acts

                converged = errors_count == 0
                if saved_trace_for_epoch is not None or converged:
                    s_idx, sx, st, sw0, sb0, snet, syh, serr, sw1, sb1 = (
                        saved_trace_for_epoch
                        if saved_trace_for_epoch is not None
                        else (0, X_tr[0], float(y_bin[0]), w, b, *perceptron_forward(X_tr[0], w, b, threshold, bipolar), 0.0, w, b)
                    )
                    traces.append(
                        build_perceptron_trace(
                            epoch=epoch,
                            max_epochs=max_epochs,
                            sample_index=s_idx,
                            x=sx,
                            target=st,
                            w_old=sw0,
                            b_old=sb0,
                            net=snet,
                            y_hat=syh,
                            error=serr,
                            w_new=sw1,
                            b_new=sb1,
                            learning_rate=lr,
                            threshold=threshold,
                            loss=tr_loss,
                            accuracy=tr_acc * 100.0,
                            converged=converged,
                            bipolar=bipolar,
                        )
                    )
                if converged:
                    break

            X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
            y_eval_raw = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
            y_eval_bin = np.where(y_eval_raw == high_cls, pos_val, neg_val) if len(unique_classes) == 2 else y_eval_raw
            y_pred_bin = np.array([perceptron_forward(x, w, b, threshold, bipolar)[1] for x in X_eval])
            # Map back to original class values
            y_pred_orig = np.where(y_pred_bin == pos_val, high_cls, low_cls) if len(unique_classes) == 2 else y_pred_bin
            residuals = (y_eval_bin - y_pred_bin).tolist()
            eval_out = compute_classification_metrics(y_eval_raw, y_pred_orig, labels=class_labels)
            arch_str = f"{n_features}-1"
            arch_graph = build_architecture_graph(
                [n_features, 1],
                ["Input Layer", "Output Layer"],
                [[b]],
                [[[float(wi)] for wi in w]],
                feature_names=feature_names,
                output_names=["y1"],
                layer_activations=[X_tr[0].tolist(), [float(last_activations[0]) if last_activations else 0.0]],
            )
            state = ModelState(
                method_id=self.method_id,
                architecture=arch_str,
                params={"learning_rate": lr, "threshold": threshold, "bipolar": bipolar, "low_cls": low_cls, "high_cls": high_cls},
                weights={"w": w.tolist(), "b": float(b), "is_multiclass": False},
            )
        else:
            # Multi-class One-vs-Rest Perceptron
            n_cls = len(unique_classes)
            W = rng.uniform(-0.2, 0.2, size=(n_features, n_cls))
            B = np.zeros(n_cls, dtype=float)
            tracker = WeightTracker()
            train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = [], [], [], []
            neuron_act_hist = {f"y{k+1}": [] for k in range(n_cls)}
            traces = []
            X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
            y_v = np.asarray(y_val, dtype=float).ravel() if y_val is not None and len(y_val) else y_tr
            converged = False
            epochs_run = 0

            for epoch in range(1, max_epochs + 1):
                epochs_run = epoch
                W0, B0 = W.copy(), B.copy()
                errors = 0
                for idx in range(n_samples):
                    x_i = X_tr[idx]
                    for c_idx, cls_val in enumerate(unique_classes):
                        t_c = 1.0 if y_tr[idx] == cls_val else 0.0
                        net, yh = perceptron_forward(x_i, W[:, c_idx], B[c_idx], threshold=threshold, bipolar=False)
                        w_new, b_new, err = perceptron_update(x_i, W[:, c_idx], B[c_idx], t_c, yh, learning_rate=lr)
                        W[:, c_idx] = w_new
                        B[c_idx] = b_new
                        if err != 0.0:
                            errors += 1

                tracker.record_delta([W0, B0], [W, B])
                tr_scores = X_tr @ W + B
                val_scores = X_v @ W + B
                tr_pred = np.array([unique_classes[i] for i in np.argmax(tr_scores, axis=1)])
                val_pred = np.array([unique_classes[i] for i in np.argmax(val_scores, axis=1)])
                tr_acc = float(np.mean(tr_pred == y_tr))
                val_acc = float(np.mean(val_pred == y_v))
                tr_loss = 1.0 - tr_acc
                val_loss = 1.0 - val_acc
                train_loss_hist.append(round(tr_loss, 6))
                val_loss_hist.append(round(val_loss, 6))
                train_acc_hist.append(round(tr_acc, 4))
                val_acc_hist.append(round(val_acc, 4))
                for c_idx in range(n_cls):
                    neuron_act_hist[f"y{c_idx+1}"].append(round(float(np.mean(tr_scores[:, c_idx] >= threshold)), 4))

                converged = errors == 0
                if epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 30) == 0 or converged:
                    t0 = 1.0 if y_tr[0] == unique_classes[0] else 0.0
                    net0, yh0 = perceptron_forward(X_tr[0], W[:, 0], B[0], threshold=threshold)
                    traces.append(
                        build_perceptron_trace(
                            epoch=epoch,
                            max_epochs=max_epochs,
                            sample_index=0,
                            x=X_tr[0],
                            target=t0,
                            w_old=W[:, 0],
                            b_old=B[0],
                            net=net0,
                            y_hat=yh0,
                            error=t0 - yh0,
                            w_new=W[:, 0],
                            b_new=B[0],
                            learning_rate=lr,
                            threshold=threshold,
                            loss=tr_loss,
                            accuracy=tr_acc * 100.0,
                            converged=converged,
                        )
                    )
                if converged:
                    break

            X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
            y_eval_raw = np.asarray(y_test, dtype=float).ravel() if y_test is not None and len(y_test) else y_tr
            eval_scores = X_eval @ W + B
            y_pred_orig = np.array([unique_classes[i] for i in np.argmax(eval_scores, axis=1)])
            residuals = (y_eval_raw - y_pred_orig).tolist()
            eval_out = compute_classification_metrics(y_eval_raw, y_pred_orig, labels=class_labels)
            last_activations = (tr_scores[:, 0] >= threshold).astype(float).tolist()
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
                params={"learning_rate": lr, "threshold": threshold, "classes": unique_classes},
                weights={"W": W.tolist(), "B": B.tolist(), "is_multiclass": True},
            )

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type="classification",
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
            activation_samples=[round(float(v), 4) for v in last_activations[:200]],
            residuals=[round(float(r), 4) for r in residuals[:200]],
            y_true=y_eval_raw.tolist(),
            y_pred=y_pred_orig.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=arch_graph,
            traces=traces,
            model_state=state,
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if state.weights.get("is_multiclass"):
            W = np.asarray(state.weights["W"], dtype=float)
            B = np.asarray(state.weights["B"], dtype=float)
            classes = state.params["classes"]
            scores = X_arr @ W + B
            return np.array([classes[i] for i in np.argmax(scores, axis=1)])
        w = np.asarray(state.weights["w"], dtype=float)
        b = float(state.weights["b"])
        threshold = float(state.params.get("threshold", 0.0))
        bipolar = bool(state.params.get("bipolar", False))
        high_cls = state.params.get("high_cls", 1.0)
        low_cls = state.params.get("low_cls", 0.0)
        preds = np.array([perceptron_forward(x, w, b, threshold, bipolar)[1] for x in X_arr])
        pos_val = 1.0
        return np.where(preds == pos_val, high_cls, low_cls)
