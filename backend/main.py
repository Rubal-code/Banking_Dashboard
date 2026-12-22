"""FastAPI backend serving dumped Bank Marketing ML pipelines and analytics."""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    ModelSingleOutput,
    PredictRequest,
    PredictResponse,
)
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

STATE: dict[str, Any] = {
    "models": {},
    "registry": {},
    "eda_summary": {},
    "unseen_samples": [],
}


def load_artifacts() -> None:
    """Load dumped joblib pipelines, registry metadata, EDA summary, and unseen samples."""
    registry_path = ARTIFACTS_DIR / "model_registry.json"
    eda_path = ARTIFACTS_DIR / "eda_summary.json"
    samples_path = ARTIFACTS_DIR / "unseen_samples.csv"

    if not registry_path.exists():
        raise RuntimeError(f"Missing model registry at {registry_path}. Run the ML notebook first.")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    models: dict[str, Any] = {}
    for entry in registry["models"]:
        slug = entry["slug"]
        model_file = PROJECT_ROOT / entry["model_path"]
        if not model_file.exists():
            raise RuntimeError(f"Missing dumped model file: {model_file}")
        models[slug] = joblib.load(model_file)

    STATE["registry"] = registry
    STATE["models"] = models
    STATE["eda_summary"] = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    if samples_path.exists():
        STATE["unseen_samples"] = pd.read_csv(samples_path).to_dict(orient="records")
    else:
        STATE["unseen_samples"] = []


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield
    STATE["models"].clear()


app = FastAPI(
    title="Bank Term Deposit ML API",
    description="FastAPI backend serving 7 trained scikit-learn/XGBoost pipelines on Bank Marketing data.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_slug(requested_slug: str) -> str:
    if not STATE["models"]:
        load_artifacts()
    if requested_slug == "best":
        return STATE["registry"]["best_model_slug"]
    if requested_slug not in STATE["models"]:
        available = list(STATE["models"].keys())
        raise HTTPException(status_code=404, detail=f"Unknown model '{requested_slug}'. Available: {available}")
    return requested_slug


def _get_model_meta(slug: str) -> dict[str, Any]:
    for entry in STATE["registry"]["models"]:
        if entry["slug"] == slug:
            return entry
    raise HTTPException(status_code=404, detail=f"Metadata missing for model '{slug}'")


def _compute_confidence_tier(prob_yes: float, threshold: float) -> str:
    margin = abs(prob_yes - threshold)
    if margin >= 0.30:
        return "High Confidence"
    if margin >= 0.12:
        return "Moderate Confidence"
    return "Borderline"


def _extract_decision_drivers(record: dict[str, Any]) -> list[str]:
    """Provide human-readable behavioral highlights grounded in EDA findings."""
    drivers: list[str] = []
    duration = int(record["duration"])
    if duration >= 350:
        drivers.append(f"Long call duration ({duration}s) strongly boosts subscription odds.")
    elif duration <= 90:
        drivers.append(f"Short call duration ({duration}s) historically correlates with 'no'.")

    if record["poutcome"] == "success":
        drivers.append("Previous campaign success (>65% historical conversion rate).")
    elif int(record["pdays"]) != 999:
        drivers.append(f"Previously contacted ({record['pdays']} days ago), higher engagement signal.")

    if record["month"] in {"mar", "sep", "oct", "dec"}:
        drivers.append(f"High-conversion campaign month ('{record['month']}').")

    if record["job"] in {"student", "retired"}:
        drivers.append(f"High-propensity demographic segment ('{record['job']}').")

    if int(record["campaign"]) >= 5:
        drivers.append(f"High contact frequency ({record['campaign']} calls) increases contact fatigue.")

    if record["contact"] == "cellular":
        drivers.append("Cellular channel outperforms landline telephone outreach.")

    if not drivers:
        drivers.append("Profile sits near typical baseline campaign characteristics.")
    return drivers[:5]


def _score_single(slug: str, df_input: pd.DataFrame, threshold: float) -> ModelSingleOutput:
    pipe = STATE["models"][slug]
    meta = _get_model_meta(slug)
    t0 = time.perf_counter()
    prob_yes = float(pipe.predict_proba(df_input)[0, 1])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    label = "yes" if prob_yes >= threshold else "no"
    return ModelSingleOutput(
        slug=slug,
        name=meta["name"],
        family=meta["family"],
        predicted_label=label,
        prob_yes=round(prob_yes, 4),
        prob_no=round(1.0 - prob_yes, 4),
        latency_ms=latency_ms,
    )


@app.get("/health")
def health_check() -> dict[str, Any]:
    if not STATE["models"]:
        load_artifacts()
    return {
        "status": "ok",
        "loaded_models": len(STATE["models"]),
        "best_model_slug": STATE["registry"].get("best_model_slug"),
        "best_model_name": STATE["registry"].get("best_model_name"),
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    if not STATE["registry"]:
        load_artifacts()
    return STATE["registry"]


@app.get("/eda")
def get_eda() -> dict[str, Any]:
    if not STATE["eda_summary"]:
        load_artifacts()
    plots = sorted([p.name for p in PLOTS_DIR.glob("*.png")]) if PLOTS_DIR.exists() else []
    return {
        "summary": STATE["eda_summary"],
        "available_plots": plots,
    }


@app.get("/plots/{plot_name}")
def get_plot(plot_name: str) -> FileResponse:
    safe_name = Path(plot_name).name
    target = (PLOTS_DIR / safe_name).resolve()
    if target.parent != PLOTS_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail=f"Plot '{safe_name}' not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/unseen-samples")
def get_unseen_samples(limit: int = 60) -> dict[str, Any]:
    if not STATE["unseen_samples"]:
        load_artifacts()
    samples = STATE["unseen_samples"][: max(1, min(limit, 200))]
    return {"count": len(samples), "samples": samples}


@app.post("/predict", response_model=PredictResponse)
def predict_single(req: PredictRequest) -> PredictResponse:
    slug = _resolve_slug(req.model_slug)
    record_dict = req.customer.model_dump()
    df_input = pd.DataFrame([record_dict], columns=RAW_FEATURE_COLUMNS)

    selected_out = _score_single(slug, df_input, req.threshold)
    meta = _get_model_meta(slug)

    comparison: list[ModelSingleOutput] = []
    if req.compare_all:
        for entry in STATE["registry"]["models"]:
            comparison.append(_score_single(entry["slug"], df_input, req.threshold))
    else:
        comparison = [selected_out]

    return PredictResponse(
        selected_model=selected_out,
        threshold=req.threshold,
        confidence_tier=_compute_confidence_tier(selected_out.prob_yes, req.threshold),
        decision_drivers=_extract_decision_drivers(record_dict),
        model_benchmark={
            "validation_metrics": meta["validation_metrics"],
            "test_metrics": meta["test_metrics"],
            "description": meta["description"],
        },
        all_models_comparison=comparison,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    slug = _resolve_slug(req.model_slug)
    pipe = STATE["models"][slug]
    meta = _get_model_meta(slug)

    raw_rows = [r.model_dump() for r in req.records]
    df_full = pd.DataFrame(raw_rows)
    df_features = df_full[RAW_FEATURE_COLUMNS].copy()

    t0 = time.perf_counter()
    probs_yes = pipe.predict_proba(df_features)[:, 1]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    preds_binary = (probs_yes >= req.threshold).astype(int)
    pred_labels = np.where(preds_binary == 1, "yes", "no")

    rows_out: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        item = dict(row)
        item["predicted_y"] = str(pred_labels[idx])
        item["prob_yes"] = round(float(probs_yes[idx]), 4)
        item["prob_no"] = round(float(1.0 - probs_yes[idx]), 4)
        if row.get("actual_y") is not None:
            item["correct"] = item["predicted_y"] == row["actual_y"]
        rows_out.append(item)

    yes_count = int((preds_binary == 1).sum())
    total = len(rows_out)

    eval_block: dict[str, Any] | None = None
    if "actual_y" in df_full.columns and df_full["actual_y"].notna().all():
        y_true = (df_full["actual_y"] == "yes").astype(int).to_numpy()
        eval_metrics: dict[str, Any] = {
            "accuracy": round(float(accuracy_score(y_true, preds_binary)), 4),
            "precision": round(float(precision_score(y_true, preds_binary, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds_binary, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds_binary, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_true, preds_binary, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_true, preds_binary, labels=[0, 1], target_names=["no", "yes"], output_dict=True, zero_division=0
            ),
            "classification_report_text": classification_report(
                y_true, preds_binary, labels=[0, 1], target_names=["no", "yes"], zero_division=0
            ),
        }
        if len(np.unique(y_true)) == 2:
            eval_metrics["roc_auc"] = round(float(roc_auc_score(y_true, probs_yes)), 4)
        eval_block = eval_metrics

    return BatchPredictResponse(
        model_slug=slug,
        model_name=meta["name"],
        threshold=req.threshold,
        total_records=total,
        predicted_yes_count=yes_count,
        predicted_no_count=total - yes_count,
        predicted_yes_rate_pct=round((yes_count / total) * 100.0, 2),
        latency_ms=latency_ms,
        predictions=rows_out,
        evaluation_on_batch=eval_block,
    )
