from fastapi.testclient import TestClient

from src.api import create_app


class FakePredictor:
    def info(self):
        return {
            "best_model": "fake",
            "feature_count": 30,
            "threshold": 0.5,
            "metrics": {"accuracy": 0.9, "roc_auc": 0.95},
            "top_features": [],
        }

    def predict(self, rows, threshold=None):
        return [
            {
                "label": 0,
                "label_name": "malignant",
                "confidence": 0.9,
                "malignant_probability": 0.9,
                "benign_probability": 0.1,
                "risk_level": "high",
                "threshold": 0.5,
                "probabilities": {"malignant": 0.9, "benign": 0.1},
            }
            for _ in rows
        ]


def test_health_classes_and_examples():
    client = TestClient(create_app(FakePredictor()))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert len(client.get("/api/classes").json()["classes"]) == 2
    assert len(client.get("/api/examples").json()["examples"]) == 2


def test_prediction_endpoints():
    client = TestClient(create_app(FakePredictor()))
    response = client.post("/api/predict", json={"features": {"mean_radius": 17.99}})
    assert response.status_code == 200
    assert response.json()["label_name"] == "malignant"
    batch = client.post("/api/predict/batch", json={"rows": [{"mean_radius": 17.99}, {"mean_radius": 12.0}]})
    assert batch.status_code == 200
    assert len(batch.json()) == 2


def test_validation_errors():
    client = TestClient(create_app(FakePredictor()))
    assert client.post("/api/predict", json={"threshold": 1.5}).status_code == 422
    assert client.post("/api/predict/batch", json={"rows": []}).status_code == 422
