"""SQLite database connection and schema bootstrap."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from ..config import DATABASE_DIR, DB_PATH


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path or DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(db_path: Optional[Path] = None) -> None:
    schema_file = DATABASE_DIR / "schema.sql"
    seed_file = DATABASE_DIR / "seed.sql"
    with db_session(db_path) as conn:
        if schema_file.exists():
            conn.executescript(schema_file.read_text(encoding="utf-8"))
        if seed_file.exists():
            conn.executescript(seed_file.read_text(encoding="utf-8"))
