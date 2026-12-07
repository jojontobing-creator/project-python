"""Dataset repository."""
import json
from typing import Any, Dict, List, Optional
from ..connection import db_session


class DatasetRepository:
    def list_all(self) -> List[Dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_by_id(self, dataset_id: int) -> Optional[Dict[str, Any]]:
        with db_session() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def get_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        with db_session() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE name = ?", (name,)).fetchone()
            return self._row_to_dict(row) if row else None

    def create(
        self,
        name: str,
        filename: str,
        file_path: str,
        source_type: str,
        task_type: str,
        row_count: int,
        col_count: int,
        target_column: Optional[str],
        feature_columns: List[str],
        summary: Dict[str, Any],
        owner_id: Optional[int] = None,
    ) -> int:
        with db_session() as conn:
            cur = conn.execute(
                """
                INSERT INTO datasets
                (name, filename, file_path, source_type, task_type, row_count, col_count, target_column, feature_columns_json, summary_json, owner_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    filename,
                    file_path,
                    source_type,
                    task_type,
                    row_count,
                    col_count,
                    target_column,
                    json.dumps(feature_columns),
                    json.dumps(summary),
                    owner_id,
                ),
            )
            return int(cur.lastrowid)

    def update_metadata(
        self,
        dataset_id: int,
        row_count: Optional[int] = None,
        col_count: Optional[int] = None,
        target_column: Optional[str] = None,
        feature_columns: Optional[List[str]] = None,
        summary: Optional[Dict[str, Any]] = None,
        task_type: Optional[str] = None,
    ) -> None:
        with db_session() as conn:
            if row_count is not None:
                conn.execute("UPDATE datasets SET row_count = ? WHERE id = ?", (row_count, dataset_id))
            if col_count is not None:
                conn.execute("UPDATE datasets SET col_count = ? WHERE id = ?", (col_count, dataset_id))
            if target_column is not None:
                conn.execute("UPDATE datasets SET target_column = ? WHERE id = ?", (target_column, dataset_id))
            if feature_columns is not None:
                conn.execute(
                    "UPDATE datasets SET feature_columns_json = ? WHERE id = ?",
                    (json.dumps(feature_columns), dataset_id),
                )
            if summary is not None:
                conn.execute("UPDATE datasets SET summary_json = ? WHERE id = ?", (json.dumps(summary), dataset_id))
            if task_type is not None:
                conn.execute("UPDATE datasets SET task_type = ? WHERE id = ?", (task_type, dataset_id))

    def delete(self, dataset_id: int) -> None:
        with db_session() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    def count(self) -> int:
        with db_session() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0])

    @staticmethod
    def _row_to_dict(row: Any) -> Dict[str, Any]:
        d = dict(row)
        d["feature_columns"] = json.loads(d.pop("feature_columns_json", "[]") or "[]")
        d["summary"] = json.loads(d.pop("summary_json", "{}") or "{}")
        return d
