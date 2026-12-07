"""Multi-method comparison service."""
from typing import Any, Dict, List

from ..database.repositories.experiment_repo import ExperimentRepository


class ComparisonService:
    def __init__(self) -> None:
        self.exp_repo = ExperimentRepository()

    def compare_experiments(self, experiment_ids: List[int]) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        loss_series: List[Dict[str, Any]] = []
        acc_series: List[Dict[str, Any]] = []

        for eid in experiment_ids:
            exp = self.exp_repo.get_by_id(eid)
            if not exp:
                continue
            vis = exp.get("result", {}).get("visualizations", {})
            rows.append(
                {
                    "id": exp["id"],
                    "name": exp["name"],
                    "method": exp["method_name"],
                    "dataset": exp["dataset_name"],
                    "architecture": exp["architecture"],
                    "epochs_run": exp["epochs_run"],
                    "accuracy": exp["accuracy"],
                    "loss": exp["loss"],
                    "metrics": exp["metrics"],
                }
            )
            loss_series.append(
                {
                    "label": f"#{exp['id']} {exp['method_name']}",
                    "data": vis.get("loss_curve", {}).get("train_loss", []),
                }
            )
            acc_series.append(
                {
                    "label": f"#{exp['id']} {exp['method_name']}",
                    "data": vis.get("accuracy_curve", {}).get("train_acc", []),
                }
            )

        best = max(rows, key=lambda r: float(r["accuracy"] or 0.0), default=None)
        return {
            "experiments": rows,
            "best_experiment": best,
            "loss_comparison": loss_series,
            "accuracy_comparison": acc_series,
        }
