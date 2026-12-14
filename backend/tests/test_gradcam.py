import numpy as np
import tensorflow as tf

import config
from classification import build_model, build_transfer
from PIL import Image

from gradcam import compute_gradcam_heatmap, render_gradcam_overlay


def _image(size=(64, 64)):
    return (np.random.default_rng(0).random((*size, 3)) * 255).astype("float32")


def test_gradcam_cnn_depends_on_class():
    model = build_model(6, img_size=(64, 64), filters=(8, 16), dense=16)
    h0, _, probs = compute_gradcam_heatmap(model, _image(), class_index=0)
    h1, _, _ = compute_gradcam_heatmap(model, _image(), class_index=1)
    assert h0.shape[0] == h0.shape[1] and 0 <= h0.min() and h0.max() <= 1
    assert abs(probs.sum() - 1) < 1e-4
    assert not np.allclose(h0, h1)


def test_gradcam_nested_mobilenet_depends_on_class(monkeypatch):
    """Regresja: dla modelu z zagnieżdżoną bazą mapa nie może być taka sama dla każdej klasy."""
    orig = tf.keras.applications.MobileNetV2
    monkeypatch.setattr(tf.keras.applications, "MobileNetV2",
                        lambda *a, **k: orig(*a, **{**k, "weights": None}))
    model = build_transfer(6, img_size=(96, 96))
    # losowe wagi głowicy, żeby klasy się różniły
    model.layers[-1].set_weights([np.random.default_rng(1).normal(size=w.shape) for w in model.layers[-1].get_weights()])
    h0, _, _ = compute_gradcam_heatmap(model, _image((96, 96)), class_index=0)
    h1, _, _ = compute_gradcam_heatmap(model, _image((96, 96)), class_index=1)
    assert not np.allclose(h0, h1)


def test_render_overlay_size_and_colors():
    heat = np.zeros((7, 7), dtype="float32")
    heat[3, 3] = 1.0
    overlay = render_gradcam_overlay(Image.new("RGB", (400, 200), "white"), heat, max_side=100)
    assert overlay.size == (100, 50)
    r, g, b = overlay.getpixel((50, 25))   # środek: gorący punkt, więc dominuje czerwień
    assert r > b
    r0, g0, b0 = overlay.getpixel((1, 1))   # róg: zimno, więc dominuje niebieski
    assert b0 > r0
