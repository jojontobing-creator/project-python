"""Application configuration for JST Laboratory."""
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIR = BASE_DIR / "frontend"
DATABASE_DIR = BASE_DIR / "database"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "uploads"))
REPORT_DIR = Path(os.getenv("REPORT_DIR", BASE_DIR / "reports"))
DB_PATH = Path(os.getenv("JST_DB_PATH", DATABASE_DIR / "jst_laboratory.db"))

# External workspace data directory (for seeding builtin real datasets if available)
WORKSPACE_ROOT = BASE_DIR.parent
EXTERNAL_DATA_DIR = WORKSPACE_ROOT / "DATA"
EXTERNAL_SEEDS_FILE = WORKSPACE_ROOT / "seeds" / "seeds_dataset.txt"

SECRET_KEY = os.getenv("SECRET_KEY", "jst-laboratory-dev-secret-key-2026")
TOKEN_EXPIRE_HOURS = int(os.getenv("TOKEN_EXPIRE_HOURS", "24"))
DEFAULT_PRECISION = int(os.getenv("DEFAULT_PRECISION", "4"))
APP_NAME = os.getenv("APP_NAME", "JST Laboratory")
APP_VERSION = "1.0.0"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
