"""Integration tests for the FlipItNews FastAPI endpoints."""

from fastapi.testclient import TestClient

from app.api import app
from src.config import MODEL_PATH


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert isinstance(payload["model_loaded"], bool)


def test_predict_endpoint_when_model_exists():
    if not MODEL_PATH.exists():
        return
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "text": (
                    "The central bank raised interest rates today as equity markets "
                    "rallied on strong quarterly corporate earnings and bond yields."
                )
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["category"] in {
        "Business",
        "Entertainment",
        "Politics",
        "Sports",
        "Technology",
    }
    assert 0.0 <= payload["confidence"] <= 1.0
    assert abs(sum(payload["probabilities"].values()) - 1.0) < 1e-2


def test_predict_rejects_short_input():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "short"})
    assert response.status_code == 422
