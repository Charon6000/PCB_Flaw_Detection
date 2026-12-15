import json

import pytest

import config
import registry


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "models.json")
    monkeypatch.setattr(config, "DEFAULT_MODEL_ID", None)
    return tmp_path


def _write(models_dir, entries):
    (models_dir / "models.json").write_text(json.dumps(entries), encoding="utf-8")


def test_manifest_lists_models_and_availability(models_dir):
    (models_dir / "a.h5").write_bytes(b"x")
    _write(models_dir, [{"id": "a", "name": "A", "file": "a.h5"}, {"id": "b", "file": "missing.h5"}])
    infos = registry.list_models()
    assert [i.id for i in infos] == ["a", "b"]
    assert infos[0].available and not infos[1].available
    assert infos[1].name == "b"  # domyślna nazwa = id
    assert registry.default_model_id() == "a"


def test_default_model_can_be_overridden(models_dir, monkeypatch):
    _write(models_dir, [{"id": "a", "file": "a.h5"}, {"id": "b", "file": "b.h5"}])
    monkeypatch.setattr(config, "DEFAULT_MODEL_ID", "b")
    assert registry.get_model_info().id == "b"


def test_unknown_model(models_dir):
    _write(models_dir, [{"id": "a", "file": "a.h5"}])
    with pytest.raises(registry.UnknownModelError):
        registry.get_model_info("nope")


def test_manifest_rejects_path_outside_models_dir(models_dir):
    _write(models_dir, [{"id": "evil", "file": "../secret.h5"}])
    with pytest.raises(ValueError):
        registry.list_models()


def test_manifest_rejects_duplicate_ids(models_dir):
    _write(models_dir, [{"id": "a", "file": "a.h5"}, {"id": "a", "file": "b.h5"}])
    with pytest.raises(ValueError):
        registry.list_models()


def test_without_manifest_single_default_model(models_dir):
    infos = registry.list_models()
    assert [i.id for i in infos] == ["default"] and infos[0].path == config.MODEL_PATH
