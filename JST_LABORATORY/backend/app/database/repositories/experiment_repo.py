"""Experiment and trace repository."""
import json
from typing import Any, Dict, List, Optional
from ..connection import db_session


class ExperimentRepository:
    def create(
        self,
        name: str,
        dataset_id: Optional[int],
        dataset_name: str,
        method_id: str,
        method_name: str,
        architecture: str,
        params: Dict[str, Any],
        preprocessing: Dict[str, Any],
        max_epochs: int,
        owner_id: Optional[int] = None,
    ) -> int:
        with db_session() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments
                (name, dataset_id, dataset_name, method_id, method_name, architecture, params_json, preprocessing_json, status, max_epochs, owner_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    name,
                    dataset_id,
                    dataset_name,
                    method_id,
                    method_name,
                    architecture,
                    json.dumps(params),
                    json.dumps(preprocessing),
                    max_epochs,
                    owner_id,
                ),
            )
            return int(cur.lastrowid)

    def update_status(self, experiment_id: int, status: str) -> None:
        with db_session() as conn:
            conn.execute("UPDATE experiments SET status = ? WHERE id = ?", (status, experiment_id))

    def save_completion(
        self,
        experiment_id: int,
        status: str,
        architecture: str,
        epochs_run: int,
        accuracy: Optional[float],
        loss: Optional[float],
        metrics: Dict[str, Any],
        result: Dict[str, Any],
        model_state: Dict[str, Any],
    ) -> None:
        with db_session() as conn:
            conn.execute(
                """
                UPDATE experiments
                SET status = ?, architecture = ?, epochs_run = ?, accuracy = ?, loss = ?,
                    metrics_json = ?, result_json = ?, model_state_json = ?,
                    completed_at = datetime('now')
                WHERE id = ?
                """,
                (
                    status,
                    architecture,
                    epochs_run,
                    accuracy,
                    loss,
                    json.dumps(metrics),
                    json.dumps(result),
                    json.dumps(model_state),
                    experiment_id,
                ),
            )

    def save_traces(self, experiment_id: int, traces: List[Dict[str, Any]]) -> None:
        with db_session() as conn:
            conn.execute("DELETE FROM experiment_traces WHERE experiment_id = ?", (experiment_id,))
            rows = [
                (
                    experiment_id,
                    int(t.get("epoch", 1)),
                    int(t.get("sample_index", 0)),
                    json.dumps(t),
                )
                for t in traces
            ]
            conn.executemany(
                "INSERT INTO experiment_traces (experiment_id, epoch, sample_index, trace_json) VALUES (?, ?, ?, ?)",
                rows,
            )

    def get_traces(self, experiment_id: int, epoch: Optional[int] = None) -> List[Dict[str, Any]]:
        with db_session() as conn:
            if epoch is not None:
                rows = conn.execute(
                    "SELECT trace_json FROM experiment_traces WHERE experiment_id = ? AND epoch = ? ORDER BY sample_index ASC",
                    (experiment_id, epoch),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT trace_json FROM experiment_traces WHERE experiment_id = ? ORDER BY epoch ASC, sample_index ASC",
                    (experiment_id,),
                ).fetchall()
            return [json.loads(r["trace_json"]) for r in rows]

    def get_trace_epochs(self, experiment_id: int) -> List[int]:
        with db_session() as conn:
            rows = conn.execute(
                "SELECT DISTINCT epoch FROM experiment_traces WHERE experiment_id = ? ORDER BY epoch ASC",
                (experiment_id,),
            ).fetchall()
            return [int(r["epoch"]) for r in rows]

    def list_all(self, limit: int = 50) -> List[Dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT id, name, dataset_id, dataset_name, method_id, method_name, architecture,
                       status, epochs_run, max_epochs, accuracy, loss, metrics_json, created_at, completed_at
                FROM experiments
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
                out.append(d)
            return out

    def get_by_id(self, experiment_id: int) -> Optional[Dict[str, Any]]:
        with db_session() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
            d["preprocessing"] = json.loads(d.pop("preprocessing_json", "{}") or "{}")
            d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
            d["result"] = json.loads(d.pop("result_json", "{}") or "{}")
            d["model_state"] = json.loads(d.pop("model_state_json", "{}") or "{}")
            return d

    def delete(self, experiment_id: int) -> None:
        with db_session() as conn:
            conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))

    def stats(self) -> Dict[str, Any]:
        with db_session() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
            best_row = conn.execute(
                "SELECT MAX(accuracy) AS best_acc FROM experiments WHERE status = 'completed' AND accuracy IS NOT NULL"
            ).fetchone()
            best_acc = float(best_row["best_acc"]) if best_row and best_row["best_acc"] is not None else 0.0
            return {"total_experiments": total, "best_accuracy": best_acc}
