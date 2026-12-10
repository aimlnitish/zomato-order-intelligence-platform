"""FastAPI serving application for the Part E Phase 1 API."""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from typing import Any, Literal

import joblib
from chromadb.errors import NotFoundError as ChromaNotFoundError
import pandas as pd
from time import perf_counter
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app import guardrails, support_answer
from mlops.monitoring import log_prediction, record_prediction


logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[1]
ETA_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
    city: str
    weather: str = Field(pattern=r"^(clear|rain|heavy_rain)$")
    payment_mode: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)


def _raw_frame(order: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_pipeline = joblib.load(ETA_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_PATH)
    app.state.cancel_threshold = float(json.loads(THRESHOLD_PATH.read_text())["threshold"])
    yield


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


@app.get("/")
def welcome() -> dict[str, str]:
    return {"message": "Zomato Order Intelligence API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "models": {
            "eta": {"name": "eta_pipeline", "version": "saved-artifact", "features": ["restaurant_id", "order_ts", "city", "weather", "payment_mode", "items", "order_value_inr", "distance_km", "promo_used"]},
            "cancel": {"name": "cancel_pipeline", "version": "saved-artifact", "features": ["restaurant_id", "order_ts", "city", "weather", "payment_mode", "items", "order_value_inr", "distance_km", "promo_used"]},
        }
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request) -> dict[str, Any]:
    started = perf_counter()
    try:
        prediction = request.app.state.eta_pipeline.predict(_raw_frame(order))[0]
    except Exception:
        record_prediction(error=True)
        raise
    latency = (perf_counter() - started) * 1000
    try:
        log_prediction(model_version="saved-artifact", endpoint="/predict/eta", prediction=float(prediction), confidence=1.0, latency_ms=latency)
    except OSError:
        logger.exception("Failed to write ETA prediction log")
    record_prediction(latency_ms=latency)
    return {"eta_minutes": float(prediction), "model_version": "saved-artifact"}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest, request: Request) -> dict[str, Any]:
    started = perf_counter()
    pipeline = request.app.state.cancel_pipeline
    try:
        probabilities = pipeline.predict_proba(_raw_frame(order))
        classes = list(pipeline.classes_)
    except Exception:
        record_prediction(error=True)
        raise
    positive_index = classes.index(1) if 1 in classes else 1
    probability = float(probabilities[0, positive_index])
    latency = (perf_counter() - started) * 1000
    threshold = request.app.state.cancel_threshold
    try:
        log_prediction(model_version="saved-artifact", endpoint="/predict/cancel-risk", prediction=probability, confidence=max(probability, 1 - probability), latency_ms=latency)
    except OSError:
        logger.exception("Failed to write cancellation prediction log")
    record_prediction(flagged=probability >= threshold, latency_ms=latency)
    return {
        "cancel_probability": probability,
        "flag": probability >= threshold,
        "threshold": threshold,
        "model_version": "saved-artifact",
    }


@app.post("/support/ask")
def support_ask(payload: SupportRequest) -> dict[str, Any]:
    input_guard = guardrails.apply_input_guard(payload.question)
    if input_guard["blocked"]:
        return {
            "answer": guardrails.REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail": {"input": input_guard, "output": {"action": "not_run"}, "decision": "refused"},
        }
    harmful = guardrails.handle_harmful_content(payload.question)
    if harmful["action"] != "allow":
        blocked = harmful["action"] == "block"
        return {
            "answer": harmful["response"],
            "refused": blocked,
            "sources": [],
            "guardrail": {
                "input": input_guard,
                "harmful_content": {"action": harmful["action"]},
                "output": {"action": "not_run"},
                "decision": "refused" if blocked else "supportive",
            },
        }
    try:
        trace = support_answer.answer_with_trace(payload.question)
    except (ChromaNotFoundError, FileNotFoundError, ImportError, OSError) as exc:
        logger.exception("Support resources unavailable")
        raise HTTPException(status_code=503, detail="Support resources unavailable.") from exc
    answer = guardrails.sanitize_output(str(trace["answer"]))
    refused = answer == support_answer.REFUSAL or trace.get("guardrail_outcome") == "refused"
    return {
        "answer": answer,
        "refused": refused,
        "sources": list(trace.get("context_ids", [])),
        "guardrail": {
            "input": input_guard,
            "output": {"action": "sanitized" if answer != str(trace["answer"]) else "pass"},
            "decision": "refused" if refused else "allowed",
            "similarity": trace.get("similarity"),
            "threshold": trace.get("threshold"),
        },
    }
