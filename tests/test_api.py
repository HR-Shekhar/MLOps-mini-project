"""API tests using FastAPI TestClient (no raw CSV dependencies)."""

import json
import logging
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_predict_valid_request(caplog):
    payload = {
        "cows": 100,
        "buffaloes": 70,
        "fodder_price_rs": 25.0,
        "temp_c": 28.5,
        "vet_visits": 4,
        "feed_kg": 1500.0,
        "breed_mix": "mixed",
        "village_cluster": "Cluster A",
    }
    with caplog.at_level(logging.INFO, logger="mp137_api"):
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)
    assert data["prediction"] > 0


def test_predict_rejects_feed_kg_above_5000():
    payload = {
        "cows": 100,
        "buffaloes": 70,
        "fodder_price_rs": 25.0,
        "temp_c": 28.5,
        "vet_visits": 4,
        "feed_kg": 5001.0,  # Violates client rule: feed_kg <= 5000
        "breed_mix": "mixed",
        "village_cluster": "Cluster A",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_cows_below_5():
    payload = {
        "cows": 4,  # Violates client rule: cows >= 5
        "buffaloes": 70,
        "fodder_price_rs": 25.0,
        "temp_c": 28.5,
        "vet_visits": 4,
        "feed_kg": 1500.0,
        "breed_mix": "mixed",
        "village_cluster": "Cluster A",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
