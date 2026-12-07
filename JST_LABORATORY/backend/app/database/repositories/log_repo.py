"""System log repository."""
from typing import Any, Dict, List, Optional
from ..connection import db_session


class SystemLogRepository:
    def add(self, level: str, module: str, message: str, user_id: Optional[int] = None) -> None:
        with db_session() as conn:
            conn.execute(
                "INSERT INTO system_logs (level, module, message, user_id) VALUES (?, ?, ?, ?)",
                (level.upper(), module, message, user_id),
            )

    def list_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute(
                "SELECT * FROM system_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
