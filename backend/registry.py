"""Rejestr modeli dostępnych w aplikacji, opisanych w models/models.json.

Przykład wpisu (plik leży w katalogu models/):
    {"id": "cnn", "name": "Custom CNN", "file": "model.h5", "description": "Krótki opis"}
Pierwszy wpis jest modelem domyślnym (chyba że ustawiono zmienną PCB_DEFAULT_MODEL).
Wszystkie modele muszą mieć wyjścia zgodne z models/labels.json (6 klas).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import config


class UnknownModelError(KeyError):
    """Nie ma takiego modelu na liście."""


class ModelFileMissingError(FileNotFoundError):
    """Model jest na liście, ale jego pliku nie ma na dysku."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    description: str
    path: Path

    @property
    def available(self) -> bool:
        return self.path.exists()


def list_models() -> list[ModelInfo]:
    if not config.MANIFEST_PATH.exists():
        # Bez manifestu działa jeden model - ten z config.MODEL_PATH.
        return [ModelInfo("default", "Default model", "", config.MODEL_PATH)]

    root = config.MODELS_DIR.resolve()
    infos, seen = [], set()
    for entry in json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")):
        model_id = str(entry["id"])
        if model_id in seen:
            raise ValueError(f"models.json: duplicate model id '{model_id}'")
        seen.add(model_id)
        path = (root / entry["file"]).resolve()
        if root not in path.parents:  # plik musi leżeć w katalogu models/
            raise ValueError(f"models.json: file outside models directory: {entry['file']}")
        infos.append(ModelInfo(model_id, entry.get("name", model_id), entry.get("description", ""), path))
    if not infos:
        raise ValueError("models.json is empty")
    return infos


def default_model_id() -> str:
    infos = list_models()
    wanted = config.DEFAULT_MODEL_ID
    return wanted if wanted in {i.id for i in infos} else infos[0].id


def get_model_info(model_id=None) -> ModelInfo:
    model_id = model_id or default_model_id()
    for info in list_models():
        if info.id == model_id:
            return info
    raise UnknownModelError(model_id)
