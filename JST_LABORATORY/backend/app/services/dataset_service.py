"""Dataset management, parsing, preview, and builtin seeding service."""
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

from ..config import EXTERNAL_DATA_DIR, EXTERNAL_SEEDS_FILE, UPLOAD_DIR
from ..database.repositories.dataset_repo import DatasetRepository
from ..database.repositories.log_repo import SystemLogRepository
from ..utils.file_parser import analyze_dataframe, parse_dataframe_from_bytes, parse_dataframe_from_path


class DatasetService:
    def __init__(self) -> None:
        self.repo = DatasetRepository()
        self.logs = SystemLogRepository()

    def seed_builtin_datasets(self) -> None:
        """Seed standard JST & workspace datasets if DB has no datasets yet."""
        if self.repo.count() > 0:
            return

        builtin_dir = UPLOAD_DIR / "builtin"
        builtin_dir.mkdir(parents=True, exist_ok=True)

        # 1. Panduan JST Table 2.3 (A, B, C, D)
        panduan_df = pd.DataFrame(
            [
                {"x1": 1, "x2": 1, "target": 0},
                {"x1": 2, "x2": 1, "target": 0},
                {"x1": 1, "x2": 2, "target": 1},
                {"x1": 2, "x2": 2, "target": 1},
            ]
        )
        self._register_df("Contoh Panduan JST (2.3)", "panduan_jst_contoh.csv", panduan_df, builtin_dir, "target", "classification", "builtin")

        # 2. Classic XOR Gate
        xor_df = pd.DataFrame(
            [
                {"x1": 0, "x2": 0, "target": 0},
                {"x1": 0, "x2": 1, "target": 1},
                {"x1": 1, "x2": 0, "target": 1},
                {"x1": 1, "x2": 1, "target": 0},
            ]
        )
        self._register_df("Gerbang Logika XOR", "xor_gate.csv", xor_df, builtin_dir, "target", "classification", "builtin")

        # 3. Iris (4 features, 3 classes -> matches 4-5-3 architecture in screenshot!)
        iris = load_iris(as_frame=True)
        iris_df = iris.frame.copy()
        iris_df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
        self._register_df("Iris", "iris.csv", iris_df, builtin_dir, "target", "classification", "builtin")

        # 4. Wine (13 features, 3 classes)
        wine = load_wine(as_frame=True)
        wine_df = wine.frame.copy()
        self._register_df("Wine", "wine.csv", wine_df, builtin_dir, "target", "classification", "builtin")

        # 5. Breast Cancer (30 features, 2 classes)
        bc = load_breast_cancer(as_frame=True)
        bc_df = bc.frame.copy()
        self._register_df("Breast Cancer", "breast_cancer.csv", bc_df, builtin_dir, "target", "classification", "builtin")

        # 6. Workspace Wheat Seeds dataset if available
        if EXTERNAL_SEEDS_FILE.exists():
            try:
                seeds_df = parse_dataframe_from_path(EXTERNAL_SEEDS_FILE)
                seeds_df.columns = ["area", "perimeter", "compactness", "kernel_length", "kernel_width", "asymmetry", "groove_length", "target"]
                self._register_df("Wheat Seeds", "seeds_dataset.csv", seeds_df, builtin_dir, "target", "classification", "builtin")
            except Exception:
                pass

        # 7. Workspace Data Tebu if available
        tebu_path = EXTERNAL_DATA_DIR / "data_tebu.csv"
        if tebu_path.exists():
            try:
                tebu_df = parse_dataframe_from_path(tebu_path)
                self._register_df("Produksi Tebu (Regresi)", "data_tebu.csv", tebu_df, builtin_dir, "Target gula (ton)", "regression", "builtin")
            except Exception:
                pass

    def _register_df(
        self,
        name: str,
        filename: str,
        df: pd.DataFrame,
        folder: Path,
        target_col: str,
        task_type: str,
        source_type: str,
    ) -> int:
        out_path = folder / filename
        df.to_csv(out_path, index=False)
        analysis = analyze_dataframe(df, target_col=target_col)
        return self.repo.create(
            name=name,
            filename=filename,
            file_path=str(out_path),
            source_type=source_type,
            task_type=task_type,
            row_count=analysis["row_count"],
            col_count=analysis["col_count"],
            target_column=analysis["target_column"],
            feature_columns=analysis["feature_columns"],
            summary=analysis,
        )

    def upload_dataset(
        self,
        content: bytes,
        filename: str,
        name: Optional[str] = None,
        target_col: Optional[str] = None,
        owner_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        df = parse_dataframe_from_bytes(content, filename)
        safe_name = Path(filename).name
        target_path = UPLOAD_DIR / safe_name
        if target_path.exists():
            stem, suf = target_path.stem, target_path.suffix
            idx = 1
            while (UPLOAD_DIR / f"{stem}_{idx}{suf}").exists():
                idx += 1
            target_path = UPLOAD_DIR / f"{stem}_{idx}{suf}"
        target_path.write_bytes(content)

        analysis = analyze_dataframe(df, target_col=target_col)
        ds_id = self.repo.create(
            name=name or Path(filename).stem,
            filename=target_path.name,
            file_path=str(target_path),
            source_type="upload",
            task_type=analysis["task_type"],
            row_count=analysis["row_count"],
            col_count=analysis["col_count"],
            target_column=analysis["target_column"],
            feature_columns=analysis["feature_columns"],
            summary=analysis,
            owner_id=owner_id,
        )
        self.logs.add("INFO", "dataset", f"Dataset '{name or target_path.name}' berhasil diunggah ({analysis['row_count']} baris).", owner_id)
        return self.repo.get_by_id(ds_id)  # type: ignore

    def load_dataframe(self, dataset_id: int) -> pd.DataFrame:
        ds = self.repo.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset ID {dataset_id} tidak ditemukan.")
        return parse_dataframe_from_path(Path(ds["file_path"]))

    def preview(self, dataset_id: int, limit: int = 25) -> Dict[str, Any]:
        ds = self.repo.get_by_id(dataset_id)
        if not ds:
            raise ValueError(f"Dataset ID {dataset_id} tidak ditemukan.")
        df = parse_dataframe_from_path(Path(ds["file_path"]))
        head_df = df.head(limit)
        safe_rows: List[Dict[str, Any]] = []
        for rec in head_df.to_dict(orient="records"):
            row_clean: Dict[str, Any] = {}
            for k, v in rec.items():
                if pd.isna(v):
                    row_clean[str(k)] = ""
                elif hasattr(v, "item"):
                    val = v.item()
                    row_clean[str(k)] = "" if (isinstance(val, float) and not pd.notna(val)) else val
                elif hasattr(v, "isoformat"):
                    row_clean[str(k)] = v.isoformat()
                else:
                    row_clean[str(k)] = v
            safe_rows.append(row_clean)
        return {"dataset": ds, "columns": [str(c) for c in df.columns], "rows": safe_rows}
