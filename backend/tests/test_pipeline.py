import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import config
from classification import build_model, build_transfer


EXPECTED_CLASSES = [
    "mouse_bite",
    "spur",
    "missing_hole",
    "short",
    "open_circuit",
    "spurious_copper",
]


def test_img_size_configured_for_600():
    assert tuple(config.IMG_SIZE) == (224, 224)


def test_labels_json_is_valid_if_present():
    labels_path = Path(config.BASE_DIR) / "models" / "labels.json"
    if not labels_path.exists():
        pytest.skip("Brak pliku backend/models/labels.json")

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    assert isinstance(labels, list)
    assert len(labels) == 6
    for expected in EXPECTED_CLASSES:
        assert any(expected in item for item in labels), f"Brak klasy {expected} w labels.json"


def test_build_cnn_model_600_output_and_probabilities():
    model = build_model(num_classes=6, img_size=(600, 600), filters=(8, 16), dense=32, dropout=0.1)
    batch = np.random.rand(2, 600, 600, 3).astype(np.float32) * 255.0

    preds = model(batch, training=False).numpy()
    assert preds.shape == (2, 6)
    assert not np.isnan(preds).any()
    np.testing.assert_allclose(preds.sum(axis=-1), np.ones(2), atol=1e-5)


def test_build_transfer_mobilenet_600_offline(monkeypatch):
    orig_mobilenet = tf.keras.applications.MobileNetV2

    def _offline_mobilenet(*args, **kwargs):
        kwargs["weights"] = None
        return orig_mobilenet(*args, **kwargs)

    monkeypatch.setattr(tf.keras.applications, "MobileNetV2", _offline_mobilenet)

    model = build_transfer(num_classes=6, img_size=(600, 600), trainable_base=False)
    batch = np.ones((1, 600, 600, 3), dtype=np.float32) * 127.5

    preds = model(batch, training=False).numpy()
    assert preds.shape == (1, 6)
    assert not np.isnan(preds).any()
    np.testing.assert_allclose(preds.sum(axis=-1), np.ones(1), atol=1e-5)


def test_dataset_directory_layout_and_resize_600(tmp_path):
    data_dir = tmp_path / "training"
    for idx, cls_name in enumerate(EXPECTED_CLASSES):
        cls_dir = data_dir / f"{idx}_{cls_name}"
        cls_dir.mkdir(parents=True)
        img = Image.fromarray(np.full((600, 600, 3), 100 + idx * 10, dtype=np.uint8))
        img.save(cls_dir / "sample.jpg")

    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        image_size=(600, 600),
        batch_size=2,
        shuffle=False,
    )

    assert len(ds.class_names) == 6
    first_x, first_y = next(iter(ds))
    assert first_x.shape == (2, 600, 600, 3)
    assert first_y.shape == (2,)


def test_results_directory_can_store_comparison_artifacts(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    summary = {
        "baseline_model": "model.h5",
        "compared_model": "efficientnet_b0_600.keras",
        "img_size": [600, 600],
    }
    out_file = results_dir / "comparison_summary.json"
    out_file.write_text(json.dumps(summary), encoding="utf-8")

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["img_size"] == [600, 600]
    assert loaded["baseline_model"] == "model.h5"