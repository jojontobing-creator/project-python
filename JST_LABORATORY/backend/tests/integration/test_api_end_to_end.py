"""End-to-end API integration tests using an isolated temporary SQLite database."""
import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_full_api_workflow(tmp_path, monkeypatch):
    db_file = tmp_path / "test_jst.db"
    monkeypatch.setenv("JST_DB_PATH", str(db_file))
    import backend.app.config as cfg
    import backend.app.database.connection as conn_mod
    monkeypatch.setattr(cfg, "DB_PATH", db_file)
    monkeypatch.setattr(conn_mod, "DB_PATH", db_file)

    from backend.app.main import app

    with TestClient(app) as client:
        # 1. Health & System overview
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        sys_r = client.get("/api/admin/system")
        assert sys_r.status_code == 200
        assert sys_r.json()["methods_count"] == 19
        assert sys_r.json()["datasets_count"] >= 4
        assert sys_r.json()["experiments_count"] >= 3

        # 2. Catalog
        cat_r = client.get("/api/algorithms/catalog")
        assert cat_r.status_code == 200
        assert cat_r.json()["total"] == 19

        # 3. Upload custom CSV
        csv_bytes = b"x1,x2,target\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n"
        up_r = client.post("/api/datasets/upload", files={"file": ("xor_test.csv", csv_bytes, "text/csv")}, data={"name": "XOR Test"})
        assert up_r.status_code == 201
        ds_id = up_r.json()["dataset"]["id"]

        # 4. Run MLP experiment on uploaded dataset
        run_r = client.post("/api/experiments/run", json={
            "dataset_id": ds_id,
            "method_id": "mlp",
            "params": {"hidden_layers": [4], "max_epochs": 50, "learning_rate": 0.2},
            "preprocessing": {"scaler_type": "none"},
        })
        assert run_r.status_code == 200
        exp = run_r.json()["experiment"]
        exp_id = exp["id"]
        assert exp["status"] == "completed"

        # 5. Fetch calculation trace
        tr_r = client.get(f"/api/calculations/experiment/{exp_id}/trace")
        assert tr_r.status_code == 200
        assert tr_r.json()["trace"] is not None

        # 6. Manual Panduan JST calculation API
        man_r = client.post("/api/calculations/manual", json={"method_id": "adaline", "inputs": [1.0, 1.0], "target": 1.0})
        assert man_r.status_code == 200
        assert man_r.json()["trace"]["neurons"][0]["net_input"] == 0.1

        # 7. Export PDF & Excel reports
        pdf_r = client.get(f"/api/reports/{exp_id}/pdf")
        assert pdf_r.status_code == 200
        assert pdf_r.headers["content-type"] == "application/pdf"

        xlsx_r = client.get(f"/api/reports/{exp_id}/excel")
        assert xlsx_r.status_code == 200
        assert "spreadsheetml" in xlsx_r.headers["content-type"]
