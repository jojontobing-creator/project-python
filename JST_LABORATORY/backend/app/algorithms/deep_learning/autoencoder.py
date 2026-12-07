"""Autoencoder (Unsupervised reconstruction neural network)."""
from typing import Any, Optional
import numpy as np

from ..base.algorithm_interface import BaseJSTAlgorithm
from ..base.eval_utils import build_architecture_graph, compute_regression_metrics
from ..base.model_state import ModelState
from ..base.result_schema import TrainingResult
from ..conventional.mlp.architecture import initialize_mlp_layers
from ..conventional.mlp.backward import mlp_backward
from ..conventional.mlp.forward import mlp_forward
from ..conventional.mlp.loss import compute_mlp_loss
from ..conventional.mlp.optimizer import MLPOptimizer
from ..conventional.mlp.trace import build_mlp_trace
from ...calculation_engine.weight_tracker import WeightTracker


class AutoencoderAlgorithm(BaseJSTAlgorithm):
    method_id = "autoencoder"
    method_name = "Autoencoder"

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
        X_v = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) else X_tr
        n_samples, n_features = X_tr.shape
        latent_dim = min(int(params.get("latent_dim", max(2, n_features // 2))), max(1, n_features))
        lr = float(params.get("learning_rate", 0.05))
        max_epochs = int(params.get("max_epochs", 120))
        seed = int(params.get("random_seed", 42))

        layer_sizes = [n_features, latent_dim, n_features]
        weights, biases = initialize_mlp_layers(layer_sizes, "tanh", seed=seed)
        opt = MLPOptimizer("adam", learning_rate=lr)
        tracker = WeightTracker()
        loss_hist, val_loss_hist, acc_hist = [], [], []
        act_hist = {f"h{j+1}": [] for j in range(min(latent_dim, 6))}
        traces = []

        for epoch in range(1, max_epochs + 1):
            w0, b0 = [w.copy() for w in weights], [b.copy() for b in biases]
            cache = mlp_forward(X_tr, weights, biases, "tanh", "linear")
            grads = mlp_backward(X_tr, cache, weights, "tanh", "linear", loss_type="mse")
            weights, biases = opt.step(weights, biases, grads["grad_w"], grads["grad_b"])
            tracker.record_delta(w0 + b0, weights + biases)

            tr_out = mlp_forward(X_tr, weights, biases, "tanh", "linear")["activations"][-1]
            val_out = mlp_forward(X_v, weights, biases, "tanh", "linear")["activations"][-1]
            tr_l = compute_mlp_loss(X_tr, tr_out, "mse")
            val_l = compute_mlp_loss(X_v, val_out, "mse")
            loss_hist.append(round(tr_l, 6))
            val_loss_hist.append(round(val_l, 6))
            acc_hist.append(round(max(0.0, 1.0 - tr_l), 4))
            lat = cache["activations"][1]
            for j in range(min(latent_dim, 6)):
                act_hist[f"h{j+1}"].append(round(float(np.mean(lat[:, j])), 4))

            if epoch == 1 or epoch == max_epochs or epoch % max(1, max_epochs // 20) == 0:
                traces.append(
                    build_mlp_trace(
                        epoch=epoch,
                        max_epochs=max_epochs,
                        sample_index=0,
                        x_sample=X_tr[0],
                        t_sample=X_tr[0],
                        weights_before=w0,
                        biases_before=b0,
                        hidden_activation="tanh",
                        output_activation="linear",
                        loss_type="mse",
                        learning_rate=lr,
                        epoch_loss=tr_l,
                        epoch_acc=acc_hist[-1] * 100.0,
                        converged=(epoch == max_epochs),
                        method_id=self.method_id,
                    )
                )

        X_eval = np.asarray(X_test, dtype=float) if X_test is not None and len(X_test) else X_tr
        recon = mlp_forward(X_eval, weights, biases, "tanh", "linear")["activations"][-1]
        eval_out = compute_regression_metrics(X_eval.ravel(), recon.ravel())

        return TrainingResult(
            method_id=self.method_id,
            method_name=self.method_name,
            task_type="regression",
            architecture="-".join(str(s) for s in layer_sizes),
            epochs_run=max_epochs,
            max_epochs=max_epochs,
            converged=True,
            train_loss_history=loss_hist,
            val_loss_history=val_loss_hist,
            train_acc_history=acc_hist,
            val_acc_history=acc_hist,
            weight_delta_history=tracker.delta_history,
            neuron_activation_history=act_hist,
            activation_samples=[round(float(v), 4) for v in cache["activations"][1].ravel()[:200]],
            residuals=[round(float(r), 4) for r in (X_eval.ravel() - recon.ravel())[:200]],
            y_true=X_eval.ravel()[:100].tolist(),
            y_pred=recon.ravel()[:100].tolist(),
            metrics=eval_out["metrics"],
            confusion_matrix=None,
            architecture_graph=build_architecture_graph(layer_sizes, ["Input", "Latent Bottleneck", "Reconstruction"], [b.tolist() for b in biases], [w.tolist() for w in weights]),
            traces=traces,
            model_state=ModelState(method_id=self.method_id, architecture="-".join(str(s) for s in layer_sizes), weights={"weights": [w.tolist() for w in weights], "biases": [b.tolist() for b in biases]}),
        )

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        weights = [np.asarray(w, dtype=float) for w in state.weights["weights"]]
        biases = [np.asarray(b, dtype=float) for b in state.weights["biases"]]
        return mlp_forward(X, weights, biases, "tanh", "linear")["activations"][-1]
