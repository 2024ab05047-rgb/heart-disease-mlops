from fastapi.testclient import TestClient

from src import api


class DummyModel:
    def predict_proba(self, rows):
        assert len(rows) == 1
        return [[0.2, 0.8]]


def test_predict_returns_prediction(monkeypatch):
    monkeypatch.setattr(api, "model", DummyModel())
    client = TestClient(api.app)
    payload = {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["confidence"] == 0.8
