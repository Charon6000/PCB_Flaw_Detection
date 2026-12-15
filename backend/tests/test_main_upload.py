import io

import pytest
from PIL import Image

import main
from classifier import InvalidImageError


@pytest.fixture
def client():
    return main.app.test_client()


class FakeClassifier:
    PROBS = {
        "0_mouse_bite": 0.1, "1_spur": 0.2, "2_missing_hole": 0.3,
        "3_short": 0.25, "4_open_circuit": 0.1, "5_spurious_copper": 0.05,
    }

    def predict(self, data):
        Image.open(io.BytesIO(data)).verify()  # rzuci wyjątek dla niepoprawnego obrazu
        return dict(self.PROBS)

    def predict_with_gradcam(self, data):
        return self.predict(data), Image.new("RGB", (20, 10), "red")


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), "green").save(buf, "PNG")
    buf.seek(0)
    return buf


def test_upload_without_file_returns_400(client):
    resp = client.post("/", data={})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "no file uploaded"


def test_unsupported_extension_returns_415(client):
    resp = client.post("/", data={"files": (io.BytesIO(b"x"), "notes.txt")})
    assert resp.status_code == 415


def test_invalid_image_returns_422(client, monkeypatch):
    class Bad:
        def predict_with_gradcam(self, data):
            raise InvalidImageError("file is not a valid image")
    monkeypatch.setattr(main, "get_classifier", lambda model_id=None: Bad())
    resp = client.post("/", data={"files": (io.BytesIO(b"not an image"), "a.png")})
    assert resp.status_code == 422


def test_successful_prediction_has_frontend_keys(client, monkeypatch):
    monkeypatch.setattr(main, "get_classifier", lambda model_id=None: FakeClassifier())
    resp = client.post("/", data={"files": (_png(), "../../board.png")})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["file_name"] == "board.png"  # bez ścieżki
    assert set(body) == {"file_name", "model", "mouse_bite", "spur", "missing_hole",
                         "short", "opencircut", "spurious_copper", "gradcam", "gradcam_class"}
    assert body["missing_hole"] == 0.3
    assert body["gradcam_class"] == "missing_hole"  # klasa o najwyższym prawdopodobieństwie
    assert body["gradcam"].startswith("data:image/jpeg;base64,")


def test_gradcam_can_be_disabled(client, monkeypatch):
    monkeypatch.setattr(main, "get_classifier", lambda model_id=None: FakeClassifier())
    body = client.post("/?gradcam=0", data={"files": (_png(), "a.png")}).get_json()
    assert "gradcam" not in body and "gradcam_class" not in body
    assert body["missing_hole"] == 0.3


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_models_endpoint_lists_manifest(client):
    body = client.get("/models").get_json()
    ids = [m["id"] for m in body["models"]]
    assert body["default"] == ids[0] == "cnn" and "mobilenetv2" in ids
    assert all({"id", "name", "description", "available"} <= set(m) for m in body["models"])


def test_model_parameter_selects_model(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main, "get_classifier", lambda model_id=None: seen.append(model_id) or FakeClassifier())
    body = client.post("/?model=mobilenetv2", data={"files": (_png(), "a.png")}).get_json()
    assert seen == ["mobilenetv2"] and body["model"] == "mobilenetv2"
    body = client.post("/", data={"files": (_png(), "a.png")}).get_json()
    assert seen[-1] == "cnn" and body["model"] == "cnn"  # domyślny


def test_unknown_model_returns_400(client):
    resp = client.post("/?model=../../etc/passwd", data={"files": (_png(), "a.png")})
    assert resp.status_code == 400
    assert "unknown model" in resp.get_json()["error"]
