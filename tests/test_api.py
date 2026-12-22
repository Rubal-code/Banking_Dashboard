"""Automated tests for FastAPI backend endpoints and dumped ML pipelines."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app  # noqa: E402


def test_health_and_registry():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["loaded_models"] == 7
        assert data["best_model_slug"] == "xgboost"

        m = client.get("/models")
        assert m.status_code == 200
        reg = m.json()
        assert len(reg["models"]) == 7
        assert len(reg["feature_importance_best"]) == 15


def test_eda_and_plots():
    with TestClient(app) as client:
        r = client.get("/eda")
        assert r.status_code == 200
        eda = r.json()
        assert eda["summary"]["total_rows_clean"] == 32942
        assert len(eda["available_plots"]) >= 6

        plot_name = eda["available_plots"][0]
        p = client.get(f"/plots/{plot_name}")
        assert p.status_code == 200
        assert p.headers["content-type"] == "image/png"


def test_predict_single_and_all_models():
    sample_customer = {
        "age": 62,
        "job": "retired",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "month": "oct",
        "day_of_week": "thu",
        "duration": 620,
        "campaign": 1,
        "pdays": 5,
        "previous": 2,
        "poutcome": "success",
    }
    with TestClient(app) as client:
        r = client.post(
            "/predict",
            json={"customer": sample_customer, "model_slug": "best", "threshold": 0.5, "compare_all": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["selected_model"]["slug"] == "xgboost"
        assert body["selected_model"]["predicted_label"] == "yes"
        assert body["selected_model"]["prob_yes"] > 0.5
        assert len(body["all_models_comparison"]) == 7


def test_unseen_samples_and_batch_eval():
    with TestClient(app) as client:
        s = client.get("/unseen-samples?limit=30")
        assert s.status_code == 200
        samples = s.json()["samples"]
        assert len(samples) == 30

        b = client.post(
            "/predict/batch",
            json={"records": samples, "model_slug": "random_forest", "threshold": 0.5},
        )
        assert b.status_code == 200
        batch = b.json()
        assert batch["total_records"] == 30
        assert batch["evaluation_on_batch"] is not None
        assert batch["evaluation_on_batch"]["accuracy"] >= 0.70
