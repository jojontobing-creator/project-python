"""Kohonen Self-Organizing Map (SOM) clustering algorithm."""
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import silhouette_score

from ..base.algorithm_interface import BaseJSTAlgorithm
from ..base.eval_utils import build_architecture_graph
from ..base.model_state import ModelState
from ..base.result_schema import TrainingResult
from ...calculation_engine.matrix_engine import pairwise_euclidean
from ...calculation_engine.precision_handler import fmt_num
from ...calculation_engine.trace_builder import build_epoch_trace, build_neuron_detail
from ...calculation_engine.weight_tracker import WeightTracker


class KohonenSOMAlgorithm(BaseJSTAlgorithm):
    method_id = "kohonen_som"
    method_name = "Kohonen SOM"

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
        n_samples, n_features = X_tr.shape
        num_clusters = min(int(params.get("num_clusters", 3)), max(2, n_samples))
        lr0 = float(params.get("learning_rate", 0.3))
        max_epochs = int(params.get("max_epochs", 80))
        seed = int(params.get("random_seed", 42))

        rng = np.random.default_rng(seed)
        idx_init = rng.choice(n_samples, size=num_clusters, replace=False)
        W = X_tr[idx_init].copy()
        tracker = WeightTracker()
        loss_hist, acc_hist = [], []
        act_hist: Dict[str, List[float]] = {f"c{j+1}": [] for j in range(num_clusters)}
        traces = []

        for epoch in range(1, max_epochs + 1):
            W0 = W.copy()
            eta = lr0 * max(0.05, 1.0 - (epoch - 1) / max(max_epochs, 1))
            for i in range(n_samples):
                x_i = X_tr[i]
                dists = np.sqrt(np.sum((W - x_i) ** 2, axis=1))
                bmu = int(np.argmin(dists))
                W[bmu] = W[bmu] + eta * (x_i - W[bmu])
            tracker.record_delta([W0], [W])
            all_dists = pairwise_euclidean(X_tr, W)
            quant_err = float(np.mean(np.min(all_dists, axis=1)))
            loss_hist.append(round(quant_err, 6))
            sim = 1.0 / (1.0 + all_dists)
            acc_hist.append(round(float(np.mean(np.max(sim, axis=1))), 4))
            for j in range(num_clusters):
                act_hist[f"c{j+1}"].append(round(float(np.mean(sim[:, j])), 4))

            if epoch <= 5 or epoch == max_epochs or epoch % max(1, max_epochs // 25) == 0:
                d0 = all_dists[0]
                bmu0 = int(np.argmin(d0))
                neurons = [
                    build_neuron_detail(
                        neuron_id=f"c{j+1}",
                        layer="output",
                        label=f"c{j+1} (Cluster {j+1})" + (" ★ BMU" if j == bmu0 else ""),
                        net_input=float(d0[j]),
                        activation=float(1.0 / (1.0 + d0[j])),
                        activation_name="Euclidean BMU",
                        formula_latex=r"d_j = \|x - w_j\|_2, \quad w_{BMU} \leftarrow w_{BMU} + \eta(x - w_{BMU})",
                        substitution=f"d{j+1} = {fmt_num(d0[j])}",
                        weights_before=W0[j].tolist(),
                        weights_after=W[j].tolist(),
                        bias_before=0.0,
                        bias_after=0.0,
                    )
                    for j in range(num_clusters)
                ]
                traces.append(
                    build_epoch_trace(
                        epoch=epoch,
                        max_epochs=max_epochs,
                        sample_index=0,
                        sample_name="Sampel #1",
                        inputs=X_tr[0].tolist(),
                        target=f"Cluster {bmu0 + 1}",
                        steps=[
                            {"step_no": 1, "title": "Hitung Jarak ke Neuron Kompetitif", "description": "Menghitung jarak Euclidean input terhadap seluruh bobot cluster.", "formula_latex": r"d_j = \sqrt{\sum_i (x_i - w_{ji})^2}", "substitution_text": f"Min jarak = {fmt_num(d0[bmu0])}", "result": f"c{bmu0 + 1}"},
                            {"step_no": 2, "title": "Update Best Matching Unit (BMU)", "description": "Menggeser bobot BMU mendekati vektor input.", "formula_latex": r"w^* = w^* + \eta(x - w^*)", "substitution_text": f"η = {fmt_num(eta)}", "result": fmt_num(quant_err)},
                        ],
                        neurons=neurons,
                        weight_table=[{"from_to": f"Input → c{j+1}", "weights": [round(float(v), 4) for v in W[j]], "bias": 0.0} for j in range(num_clusters)],
                        loss=quant_err,
                        accuracy=acc_hist[-1] * 100.0,
                        converged=(epoch == max_epochs),
                        method_id="kohonen_som",
                    )
                )

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        eval_dists = pairwise_euclidean(X_eval, W)
        cluster_ids = np.argmin(eval_dists, axis=1)
        sil = float(silhouette_score(X_eval, cluster_ids)) if len(set(cluster_ids.tolist())) > 1 and len(X_eval) > 2 else 0.0
        q_err_eval = float(np.mean(np.min(eval_dists, axis=1)))

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type="clustering",
            architecture=f"{n_features}-{num_clusters}",
            epochs_run=max_epochs,
            max_epochs=max_epochs,
            converged=True,
            train_loss_history=loss_hist,
            val_loss_history=loss_hist,
            train_acc_history=acc_hist,
            val_acc_history=acc_hist,
            weight_delta_history=tracker.delta_history,
            neuron_activation_history=act_hist,
            activation_samples=[round(float(v), 4) for v in (1.0 / (1.0 + eval_dists)).ravel()[:200]],
            residuals=[round(float(v), 4) for v in np.min(eval_dists, axis=1)[:200]],
            y_true=cluster_ids.tolist(),
            y_pred=cluster_ids.tolist(),
            metrics={"silhouette_score": round(sil, 4), "quantization_error": round(q_err_eval, 4), "accuracy": round(max(0.0, (sil + 1.0) * 50.0), 2)},
            confusion_matrix=None,
            architecture_graph=build_architecture_graph([n_features, num_clusters], ["Input Layer", "Kohonen Map"], [[0.0] * num_clusters], [W.T.tolist()], feature_names=params.get("feature_names"), output_names=[f"c{j+1}" for j in range(num_clusters)]),
            traces=traces,
            model_state=ModelState(method_id=self.method_id, architecture=f"{n_features}-{num_clusters}", params={"num_clusters": num_clusters}, weights={"W": W.tolist()}),
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        W = np.asarray(state.weights["W"], dtype=float)
        return np.argmin(pairwise_euclidean(np.asarray(X, dtype=float), W), axis=1)
