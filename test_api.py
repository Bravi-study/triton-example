from types import SimpleNamespace

from fastapi.testclient import TestClient
from main import create_app


class FakeTritonService:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            model_name="vector_transform",
            url="triton:8000",
        )

    def readiness(self) -> tuple[bool, bool]:
        return True, True

    def predict(self, values: list[float]) -> dict[str, object]:
        scaled_values = [value * 2.5 for value in values]
        return {
            "model_name": self.settings.model_name,
            "input_values": values,
            "scaled_values": scaled_values,
            "scaled_sum": sum(scaled_values),
        }


def build_client() -> TestClient:
    app = create_app(triton_service=FakeTritonService())
    return TestClient(app)


def test_predict_returns_scaled_values() -> None:
    client = build_client()

    response = client.post("/predict", json={"values": [1.0, 2.0, 3.0]})

    assert response.status_code == 200
    assert response.json() == {
        "model_name": "vector_transform",
        "input_values": [1.0, 2.0, 3.0],
        "scaled_values": [2.5, 5.0, 7.5],
        "scaled_sum": 15.0,
    }


def test_predict_rejects_empty_vectors() -> None:
    client = build_client()

    response = client.post("/predict", json={"values": []})

    assert response.status_code == 422


def test_triton_ready_reflects_service_state() -> None:
    client = build_client()

    response = client.get("/triton/ready")

    assert response.status_code == 200
    assert response.json() == {
        "server_ready": True,
        "model_ready": True,
        "model_name": "vector_transform",
    }
