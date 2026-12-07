"""Training execution service orchestrating preprocessing, algorithm fit, visualizations, and persistence."""
from typing import Any, Dict, List, Optional
import numpy as np

from ..algorithms.registry import get_algorithm_instance, get_method_metadata
from ..database.repositories.dataset_repo import DatasetRepository
from ..database.repositories.experiment_repo import ExperimentRepository
from ..database.repositories.log_repo import SystemLogRepository
from ..preprocessing.pipeline import run_preprocessing_pipeline
from ..visualization.accuracy_data import build_accuracy_curve
from ..visualization.activation_graph import build_activation_charts
from ..visualization.confusion_matrix import format_confusion_matrix
from ..visualization.loss_data import build_loss_curve
from ..visualization.neuron_graph import format_neuron_graph
from ..visualization.weight_graph import build_weight_delta_series
from .dataset_service import DatasetService


class TrainingService:
    def __init__(self) -> None:
        self.ds_repo = DatasetRepository()
        self.exp_repo = ExperimentRepository()
        self.logs = SystemLogRepository()
        self.ds_service = DatasetService()

    def create_and_run(
        self,
        dataset_id: int,
        method_id: str,
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        preprocessing: Optional[Dict[str, Any]] = None,
        owner_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        ds = self.ds_repo.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset ID {dataset_id} tidak ditemukan.")

        meta = get_method_metadata(method_id)
        merged_params = {**meta.get("default_params", {}), **(params or {})}
        prep_cfg = {
            "missing_strategy": "drop",
            "drop_duplicates": True,
            "target_encoding": "label",
            "scaler_type": "zscore" if ds["row_count"] > 10 else "none",
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "stratify": True,
            "random_seed": int(merged_params.get("random_seed", 42)),
            **(preprocessing or {}),
        }

        max_epochs = int(merged_params.get("max_epochs", 100))
        exp_name = name or f"{meta['name']} - {ds['name']}"

        exp_id = self.exp_repo.create(
            name=exp_name,
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            method_id=meta["id"],
            method_name=meta["name"],
            architecture="-",
            params=merged_params,
            preprocessing=prep_cfg,
            max_epochs=max_epochs,
            owner_id=owner_id,
        )
        return self.execute_experiment(exp_id, owner_id=owner_id)

    def execute_experiment(self, experiment_id: int, owner_id: Optional[int] = None) -> Dict[str, Any]:
        exp = self.exp_repo.get_by_id(experiment_id)
        if not exp:
            raise ValueError(f"Eksperimen ID {experiment_id} tidak ditemukan.")

        self.exp_repo.update_status(experiment_id, "running")
        try:
            ds = self.ds_repo.get_by_id(exp["dataset_id"])
            if not ds:
                raise ValueError("Dataset eksperimen tidak ditemukan.")

            df = self.ds_service.load_dataframe(ds["id"])
            task_type = exp["params"].get("task_type") or ds["task_type"]
            prep_cfg = exp["preprocessing"]
            algo = get_algorithm_instance(exp["method_id"])

            prep_out = run_preprocessing_pipeline(
                df=df,
                feature_columns=ds["feature_columns"],
                target_column=ds["target_column"],
                task_type=task_type,
                missing_strategy=prep_cfg.get("missing_strategy", "drop"),
                drop_duplicates=bool(prep_cfg.get("drop_duplicates", True)),
                target_encoding=prep_cfg.get("target_encoding", "label"),
                scaler_type=prep_cfg.get("scaler_type", "zscore"),
                train_ratio=float(prep_cfg.get("train_ratio", 0.70)),
                val_ratio=float(prep_cfg.get("val_ratio", 0.15)),
                test_ratio=float(prep_cfg.get("test_ratio", 0.15)),
                stratify=bool(prep_cfg.get("stratify", True)),
                random_seed=int(prep_cfg.get("random_seed", 42)),
            )

            run_params = {
                **exp["params"],
                "task_type": task_type,
                "feature_names": prep_out["feature_columns"],
                "class_labels": prep_out["encoding"].get("classes", []),
            }

            result = algo.fit(
                X_train=prep_out["X_train"],
                y_train=prep_out["y_train"],
                X_val=prep_out["X_val"],
                y_val=prep_out["y_val"],
                X_test=prep_out["X_test"],
                y_test=prep_out["y_test"],
                **run_params,
            )

            visuals = {
                "loss_curve": build_loss_curve(result.train_loss_history, result.val_loss_history),
                "accuracy_curve": build_accuracy_curve(result.train_acc_history, result.val_acc_history),
                "confusion_matrix": format_confusion_matrix(result.confusion_matrix),
                "architecture_graph": format_neuron_graph(result.architecture_graph),
                "weight_delta": build_weight_delta_series(result.weight_delta_history),
                "activations": build_activation_charts(
                    result.neuron_activation_history,
                    result.activation_samples,
                    result.residuals,
                ),
            }

            payload_result = {
                "task_type": result.task_type,
                "converged": result.converged,
                "preprocessing_summary": {
                    "clean_report": prep_out["clean_report"],
                    "encoding": prep_out["encoding"],
                    "scaler": prep_out["scaler"],
                    "split_sizes": prep_out["split_sizes"],
                },
                "visualizations": visuals,
                "y_true": result.y_true[:150],
                "y_pred": result.y_pred[:150],
            }

            final_loss = result.train_loss_history[-1] if result.train_loss_history else 0.0
            final_acc = result.metrics.get("accuracy")
            self.exp_repo.save_completion(
                experiment_id=experiment_id,
                status="completed",
                architecture=result.architecture,
                epochs_run=result.epochs_run,
                accuracy=final_acc,
                loss=final_loss,
                metrics=result.metrics,
                result=payload_result,
                model_state=result.model_state.to_dict() if result.model_state else {},
            )
            self.exp_repo.save_traces(experiment_id, result.traces)
            self.logs.add("INFO", "training", f"Eksperimen #{experiment_id} ({exp['method_name']} pada {ds['name']}) selesai. Akurasi: {final_acc}%", owner_id)
            return self.exp_repo.get_by_id(experiment_id)  # type: ignore
        except Exception as exc:
            self.exp_repo.update_status(experiment_id, "failed")
            self.logs.add("ERROR", "training", f"Eksperimen #{experiment_id} gagal: {exc}", owner_id)
            raise

    def seed_initial_experiments(self) -> None:
        """Run 3 realistic starter experiments on first launch so Dashboard is immediately rich."""
        if self.exp_repo.stats()["total_experiments"] > 0:
            return
        iris = self.ds_repo.get_by_name("Iris")
        wine = self.ds_repo.get_by_name("Wine")
        bc = self.ds_repo.get_by_name("Breast Cancer")

        if iris:
            self.create_and_run(
                dataset_id=iris["id"],
                method_id="mlp",
                name="MLP pada Iris",
                params={"hidden_layers": [5], "hidden_activation": "sigmoid", "optimizer": "adam", "learning_rate": 0.08, "max_epochs": 200},
            )
        if wine:
            self.create_and_run(
                dataset_id=wine["id"],
                method_id="backpropagation_momentum",
                name="Backpropagation pada Wine",
                params={"hidden_layers": [6], "hidden_activation": "sigmoid", "learning_rate": 0.1, "max_epochs": 150},
            )
        if bc:
            self.create_and_run(
                dataset_id=bc["id"],
                method_id="rbfn",
                name="RBFN pada Breast Cancer",
                params={"num_centers": 10, "ridge_lambda": 0.01},
            )
