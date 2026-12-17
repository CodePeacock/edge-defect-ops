import cv2
import numpy as np
from fastapi.testclient import TestClient

from configs.settings import settings
from src.api.main import app


def test_health_and_predict_endpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "inference_backend", "mock")
    monkeypatch.setattr(settings, "buffer_dir", tmp_path / "api_buf")

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["backend"] == "mock"

        # Valid JPEG image
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        resp = client.post("/predict", files={"file": ("sample.jpg", buf.tobytes(), "image/jpeg")})
        assert resp.status_code == 200
        body = resp.json()
        assert body["num_defects"] == 1
        assert body["detections"][0]["class_name"] == "scratches"

        # Corrupted payload must return 422
        bad = client.post("/predict", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
        assert bad.status_code == 422
