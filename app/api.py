"""FastAPI serving layer for FlipItNews NLP category classification."""

import json
from contextlib import asynccontextmanager
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import METRICS_PATH, MODEL_PATH
from src.preprocessing import preprocess_text

_model_state: dict[str, Any] = {}


def _load_bundle() -> dict[str, Any]:
    """Load the trained model bundle from disk if not already cached."""
    if "bundle" not in _model_state:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {MODEL_PATH}. Run `python -m src.train` first."
            )
        _model_state["bundle"] = joblib.load(MODEL_PATH)
    return _model_state["bundle"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload model bundle on startup when available."""
    if MODEL_PATH.exists():
        _load_bundle()
    yield
    _model_state.clear()


app = FastAPI(
    title="FlipItNews NLP Classification API",
    description="Categorizes news articles into Business, Entertainment, Politics, Sports, or Technology.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ArticleRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Raw news article text to classify.")


class BatchArticleRequest(BaseModel):
    articles: list[str] = Field(..., min_length=1, max_length=50)


class PredictionResponse(BaseModel):
    category: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str


def _predict_single(raw_text: str) -> PredictionResponse:
    try:
        bundle = _load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]
    model_name = bundle.get("metadata", {}).get("run_name", "unknown")

    cleaned = preprocess_text(raw_text)
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Input text contains no valid alphabetic tokens after preprocessing.",
        )

    pred_idx = int(pipeline.predict([cleaned])[0])
    category = str(label_encoder.inverse_transform([pred_idx])[0])

    if hasattr(pipeline, "predict_proba"):
        probs_arr = pipeline.predict_proba([cleaned])[0]
        probs = {
            str(cls): round(float(p), 4)
            for cls, p in zip(label_encoder.classes_, probs_arr)
        }
        confidence = round(float(max(probs_arr)), 4)
    else:
        probs = {str(cls): (1.0 if str(cls) == category else 0.0) for cls in label_encoder.classes_}
        confidence = 1.0

    return PredictionResponse(
        category=category,
        confidence=confidence,
        probabilities=probs,
        model_name=model_name,
    )


@app.get("/")
def root() -> dict[str, Any]:
    """Return service overview and available endpoints."""
    return {
        "service": "FlipItNews NLP Classification API",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "model_info": "/model-info",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
        },
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and model readiness."""
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return benchmark metrics and active model metadata."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found. Train model first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ArticleRequest) -> PredictionResponse:
    """Classify a single news article."""
    return _predict_single(request.text)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchArticleRequest) -> list[PredictionResponse]:
    """Classify a batch of news articles (up to 50)."""
    return [_predict_single(text) for text in request.articles]
