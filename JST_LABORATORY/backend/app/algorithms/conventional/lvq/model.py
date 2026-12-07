"""Learning Vector Quantization (LVQ1) classification model."""
from typing import Any, Dict, List, Optional
import numpy as np

from ...base.algorithm_interface import BaseJSTAlgorithm
from ...base.eval_utils import build_architecture_graph, compute_classification_metrics
from ...base.model_state import ModelState
from ...base.result_schema import TrainingResult
from ....calculation_engine.matrix_engine import pairwise_euclidean
from ....calculation_engine.weight_tracker import WeightTracker
from .distance import compute_prototype_distances
from .trace import build_lvq_trace
from .update import lvq_update
from .winner import select_winner


class LVQAlgorithm(BaseJSTAlgorithm):
    method_id = "lvq"
    method_name = "LVQ"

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
            raise ValueError("LVQ memerlukan label kelas target untuk pelatihan supervised.")
        if str(params.get("task_type", "classification")).lower() == "regression":
            raise ValueError("Metode LVQ hanya mendukung tugas klasifikasi berbasis prototype, bukan regresi kontinu. Gunakan Adaline, MLP, atau RBFN untuk regresi.")

        lr0 = float(params.get("learning_rate", 0.1))
        max_epochs = int(params.get("max_epochs", 100))
        prototypes_per_class = int(params.get("prototypes_per_class", 1))
        lr_decay = bool(params.get("lr_decay", True))
        seed = int(params.get("random_seed", 42))
        feature_names = params.get("feature_names")
        class_labels = params.get("class_labels")

        X_tr = np.asarray(X_train, dtype=float)
        y_tr = np.asarray(y_train).ravel()
        n_samples, n_features = X_tr.shape

        X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
        y_v = np.asarray(y_val).ravel() if y_val is not None and len(y_val) else y_tr

        unique_classes = sorted(set(y_tr.tolist()))
        rng = np.random.default_rng(seed)

        if params.get("init_prototypes") is not None and params.get("prototype_classes") is not None:
            prototypes = np.asarray(params["init_prototypes"], dtype=float).copy()
            proto_classes = np.asarray(params["prototype_classes"])
        else:
            proto_list: List[np.ndarray] = []
            cls_list: List[Any] = []
            for cls in unique_classes:
                cls_idx = np.where(y_tr == cls)[0]
                k_cls = min(max(1, prototypes_per_class), len(cls_idx))
                chosen = rng.choice(cls_idx, size=k_cls, replace=False)
                for idx in chosen:
                    proto_list.append(X_tr[idx].copy())
                    cls_list.append(cls)
            prototypes = np.vstack(proto_list)
            proto_classes = np.array(cls_list)

        n_protos = len(prototypes)
        tracker = WeightTracker()
        train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist = [], [], [], []
        neuron_act_hist: Dict[str, List[float]] = {f"p{j+1}": [] for j in range(min(n_protos, 8))}
        traces: List[Dict[str, Any]] = []
        converged = False
        epochs_run = 0
        last_sims: List[float] = []

        for epoch in range(1, max_epochs + 1):
            epochs_run = epoch
            p_epoch_start = prototypes.copy()
            eta = lr0 * max(0.05, 1.0 - (epoch - 1) / max(max_epochs, 1)) if lr_decay else lr0
            saved_sample = None

            for idx in range(n_samples):
                x_i = X_tr[idx]
                t_i = y_tr[idx]
                p_before = prototypes.copy()
                dists = compute_prototype_distances(x_i, prototypes)
                w_idx, _ = select_winner(dists)
                prototypes, matched = lvq_update(x_i, prototypes, proto_classes, w_idx, t_i, learning_rate=eta)
                if idx == 0:
                    saved_sample = (idx, x_i, t_i, p_before, dists, w_idx, matched, prototypes.copy())

            tracker.record_delta([p_epoch_start], [prototypes])

            tr_dists = pairwise_euclidean(X_tr, prototypes)
            val_dists = pairwise_euclidean(X_v, prototypes)
            tr_pred = proto_classes[np.argmin(tr_dists, axis=1)]
            val_pred = proto_classes[np.argmin(val_dists, axis=1)]

            tr_acc = float(np.mean(tr_pred == y_tr))
            val_acc = float(np.mean(val_pred == y_v))
            tr_loss = float(np.mean(np.min(tr_dists, axis=1)))
            val_loss = float(np.mean(np.min(val_dists, axis=1)))

            train_loss_hist.append(round(tr_loss, 6))
            val_loss_hist.append(round(val_loss, 6))
            train_acc_hist.append(round(tr_acc, 4))
            val_acc_hist.append(round(val_acc, 4))

            sims = 1.0 / (1.0 + tr_dists)
            last_sims = sims.ravel().tolist()
            for j in range(min(n_protos, 8)):
                neuron_act_hist[f"p{j+1}"].append(round(float(np.mean(sims[:, j])), 4))

            converged = tr_acc >= 0.999 and epoch >= 5
            if saved_sample is not None and (epoch <= 10 or epoch == max_epochs or epoch % max(1, max_epochs // 40) == 0 or converged):
                s_idx, sx, st, sp0, sdists, swidx, smatch, sp1 = saved_sample
                traces.append(
                    build_lvq_trace(
                        epoch=epoch,
                        max_epochs=max_epochs,
                        sample_index=s_idx,
                        x=sx,
                        target_class=st,
                        protos_old=sp0,
                        proto_classes=proto_classes.tolist(),
                        distances=sdists,
                        winner_idx=swidx,
                        is_match=smatch,
                        protos_new=sp1,
                        learning_rate=eta,
                        loss=tr_loss,
                        accuracy=tr_acc * 100.0,
                        converged=converged,
                    )
                )
            if converged:
                break

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        y_eval = np.asarray(y_test).ravel() if y_test is not None and len(y_test) else y_tr
        eval_dists = pairwise_euclidean(X_eval, prototypes)
        y_pred = proto_classes[np.argmin(eval_dists, axis=1)]
        residuals = (np.asarray(y_eval, dtype=float) - np.asarray(y_pred, dtype=float)).tolist() if _all_numeric(y_eval) else [0.0 if a == b else 1.0 for a, b in zip(y_eval, y_pred)]
        eval_out = compute_classification_metrics(y_eval, y_pred, labels=class_labels)

        arch_str = f"{n_features}-{n_protos}"
        arch_graph = build_architecture_graph(
            layer_sizes=[n_features, n_protos],
            layer_names=["Input Layer", "Prototype Layer (LVQ)"],
            biases=[[0.0] * n_protos],
            weights=[prototypes.T.tolist()],
            feature_names=feature_names,
            output_names=[f"p{j+1}(C{proto_classes[j]})" for j in range(n_protos)],
        )

        state = ModelState(
            method_id=self.method_id,
            architecture=arch_str,
            params={"learning_rate": lr0, "prototypes_per_class": prototypes_per_class},
            weights={"prototypes": prototypes.tolist(), "proto_classes": proto_classes.tolist()},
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
            activation_samples=[round(float(v), 4) for v in last_sims[:300]],
            residuals=[round(float(r), 4) for r in residuals[:300]],
            y_true=y_eval.tolist(),
            y_pred=y_pred.tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=eval_out["confusion_matrix"],
            architecture_graph=arch_graph,
            traces=traces,
            model_state=state,
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        prototypes = np.asarray(state.weights["prototypes"], dtype=float)
        proto_classes = np.asarray(state.weights["proto_classes"])
        dists = pairwise_euclidean(np.asarray(X, dtype=float), prototypes)
        return proto_classes[np.argmin(dists, axis=1)]


def _all_numeric(arr: np.ndarray) -> bool:
    try:
        np.asarray(arr, dtype=float)
        return True
    except Exception:
        return False
