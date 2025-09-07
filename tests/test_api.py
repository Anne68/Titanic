import pytest, pandas as pd, os, joblib
from fastapi.testclient import TestClient
from api.main import app, MODEL_PATH
from src.train import main as train_main

client = TestClient(app)

@pytest.fixture(scope="session", autouse=True)
def ensure_model():
    # Train once for API tests
    if not os.path.exists(MODEL_PATH):
        train_main()
    yield

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_ok():
    payload = {
        "Pclass": 3,
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "survived" in data and "probability_survive" in data

def test_predict_simulated_error():
    payload = {
        "Pclass": 3,
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    r = client.post("/predict?simulate_error=true", json=payload)
    # The simulated incident returns 500
    assert r.status_code == 500
