"""User repository."""
from typing import Any, Dict, List, Optional
from ..connection import db_session


class UserRepository:
    def get_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        with db_session() as conn:
            row = conn.execute(
                "SELECT id, username, full_name, email, role, is_active, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with db_session() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? OR email = ?",
                (username, username),
            ).fetchone()
            return dict(row) if row else None

    def list_all(self) -> List[Dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute(
                "SELECT id, username, full_name, email, role, is_active, created_at FROM users ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def create(self, username: str, full_name: str, email: str, password_hash: str, role: str = "researcher") -> int:
        with db_session() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, full_name, email, password_hash, role) VALUES (?, ?, ?, ?, ?)",
                (username, full_name, email, password_hash, role),
            )
            return int(cur.lastrowid)

    def update_role_status(self, user_id: int, role: Optional[str] = None, is_active: Optional[int] = None) -> None:
        with db_session() as conn:
            if role is not None:
                conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            if is_active is not None:
                conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(is_active), user_id))

    def count(self) -> int:
        with db_session() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
