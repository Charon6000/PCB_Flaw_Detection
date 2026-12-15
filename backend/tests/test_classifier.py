import io

import numpy as np
import pytest
from PIL import Image

import config
import registry
from classifier import InvalidImageError, PCBClassifier, get_classifier


def test_preprocess_shape_and_range():
    buf = io.BytesIO()
    Image.new("RGBA", (50, 30), (255, 0, 0, 128)).save(buf, "PNG")
    x = PCBClassifier.preprocess(buf.getvalue())
    assert x.shape == (1, *config.IMG_SIZE, 3)
    assert x.dtype == np.float32
    assert x.max() <= 255 and x[0, 0, 0, 0] == 255  # surowe piksele, bez normalizacji


def test_preprocess_rejects_garbage():
    with pytest.raises(InvalidImageError):
        PCBClassifier.preprocess(b"definitely not an image")


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="brak pliku modelu")
def test_real_model_returns_probabilities():
    clf = PCBClassifier()
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "darkgreen").save(buf, "PNG")
    probs = clf.predict(buf.getvalue())
    assert list(probs) == clf.labels == [
        "0_mouse_bite", "1_spur", "2_missing_hole", "3_short", "4_open_circuit", "5_spurious_copper"]
    assert abs(sum(probs.values()) - 1) < 1e-3


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="brak pliku modelu")
def test_real_model_gradcam_matches_predict():
    clf = PCBClassifier()
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "darkgreen").save(buf, "PNG")
    probs = clf.predict(buf.getvalue())
    probs_gc, overlay = clf.predict_with_gradcam(buf.getvalue(), max_side=100)
    for label in probs:
        assert abs(probs[label] - probs_gc[label]) < 1e-4
    assert overlay.mode == "RGB" and max(overlay.size) == 100


@pytest.mark.skipif(not all(m.available for m in registry.list_models()), reason="brak plików modeli")
@pytest.mark.parametrize("model_id", [m.id for m in registry.list_models()])
def test_every_listed_model_predicts_with_gradcam(model_id):
    clf = get_classifier(model_id)
    assert get_classifier(model_id) is clf  # drugi raz z pamięci podręcznej
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "darkgreen").save(buf, "PNG")
    probs, overlay = clf.predict_with_gradcam(buf.getvalue(), max_side=100)
    assert len(probs) == 6 and abs(sum(probs.values()) - 1) < 1e-3
    assert max(overlay.size) == 100


def test_unknown_model_id_raises():
    with pytest.raises(registry.UnknownModelError):
        get_classifier("no-such-model")
