"""Pydantic schemas for FastAPI Bank Marketing inference and analytics endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CustomerRecord(BaseModel):
    age: int = Field(..., ge=17, le=100, description="Client age in years")
    job: str = Field(..., description="Type of job (e.g. admin., blue-collar, retired, student)")
    marital: str = Field(..., description="Marital status (married, single, divorced, unknown)")
    education: str = Field(..., description="Education level")
    default: str = Field(..., description="Has credit in default? (no, yes, unknown)")
    housing: str = Field(..., description="Has housing loan? (no, yes, unknown)")
    loan: str = Field(..., description="Has personal loan? (no, yes, unknown)")
    contact: str = Field(..., description="Contact communication type (cellular, telephone)")
    month: str = Field(..., description="Last contact month of year (mar..dec)")
    day_of_week: str = Field(..., description="Last contact day of the week (mon..fri)")
    duration: int = Field(..., ge=0, le=10000, description="Last contact duration in seconds")
    campaign: int = Field(..., ge=1, le=100, description="Number of contacts performed during this campaign")
    pdays: int = Field(..., ge=0, le=999, description="Days since client was last contacted (999 = never)")
    previous: int = Field(..., ge=0, le=50, description="Number of contacts performed before this campaign")
    poutcome: str = Field(..., description="Outcome of the previous marketing campaign")


class PredictRequest(BaseModel):
    customer: CustomerRecord
    model_slug: str = Field(default="best", description="Algorithm slug or 'best'")
    threshold: float = Field(default=0.5, ge=0.05, le=0.95, description="Decision probability threshold")
    compare_all: bool = Field(default=True, description="Also score with all 7 algorithms for comparison")


class ModelSingleOutput(BaseModel):
    slug: str
    name: str
    family: str
    predicted_label: Literal["yes", "no"]
    prob_yes: float
    prob_no: float
    latency_ms: float


class PredictResponse(BaseModel):
    selected_model: ModelSingleOutput
    threshold: float
    confidence_tier: str
    decision_drivers: list[str]
    model_benchmark: dict[str, Any]
    all_models_comparison: list[ModelSingleOutput]


class BatchItem(CustomerRecord):
    actual_y: Literal["yes", "no"] | None = None


class BatchPredictRequest(BaseModel):
    records: list[BatchItem] = Field(..., min_length=1, max_length=2000)
    model_slug: str = Field(default="best")
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class BatchPredictResponse(BaseModel):
    model_slug: str
    model_name: str
    threshold: float
    total_records: int
    predicted_yes_count: int
    predicted_no_count: int
    predicted_yes_rate_pct: float
    latency_ms: float
    predictions: list[dict[str, Any]]
    evaluation_on_batch: dict[str, Any] | None = None
