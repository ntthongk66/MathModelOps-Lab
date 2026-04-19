from fastapi.testclient import TestClient

from app.main import app, get_predictor
from app.model_service import Predictor


class DummyModel:
    def predict(self, values):
        return [float(values[0][0] ** 2)]


def test_predict_happy_path() -> None:
    app.dependency_overrides[get_predictor] = lambda: Predictor(model=DummyModel(), version="test-v1")
    client = TestClient(app)

    response = client.post("/predict", json={"x": 2.0})

    assert response.status_code == 200
    data = response.json()
    assert data["x"] == 2.0
    assert data["y_hat"] == 4.0
    assert data["model_version"] == "test-v1"

    app.dependency_overrides.clear()


def test_predict_rejects_out_of_domain_input() -> None:
    client = TestClient(app)
    response = client.post("/predict", json={"x": 10.0})

    assert response.status_code == 422


def test_health_reports_degraded_when_model_missing(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_ARTIFACT_PATH", "models/does_not_exist.joblib")
    get_predictor.cache_clear()
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert data["model_loaded"] is False
