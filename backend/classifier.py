"""Klasyfikator wad PCB: model jest wczytywany raz, a obraz czytany z pamięci."""
import io
import json
import threading
from functools import lru_cache

import numpy as np
from PIL import Image, UnidentifiedImageError

import config


class InvalidImageError(ValueError):
    """Przesłany plik nie jest poprawnym obrazem."""


class PCBClassifier:
    def __init__(self, model_path=config.MODEL_PATH, labels_path=config.LABELS_PATH):
        # TensorFlow importujemy dopiero tutaj, żeby sam import modułu był szybki
        # (np. w testach, które nie potrzebują modelu).
        import tensorflow as tf

        self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self.model = tf.keras.models.load_model(model_path)
        self._lock = threading.Lock()  # predict() na jednym modelu nie jest bezpieczny wątkowo

    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("file is not a valid image") from exc
        # 'nearest' to domyślna interpolacja load_img z Keras - tak jak w dotychczasowym kodzie.
        # Model oczekuje surowych pikseli 0-255 (bez dodatkowej normalizacji).
        img = img.resize((config.IMG_SIZE[1], config.IMG_SIZE[0]), Image.NEAREST)
        return np.expand_dims(np.asarray(img, dtype="float32"), 0)

    def predict(self, image_bytes: bytes) -> dict:
        """Zwraca {nazwa_klasy: prawdopodobieństwo} w kolejności klas z labels.json."""
        x = self.preprocess(image_bytes)
        with self._lock:
            probs = self.model.predict(x, verbose=0)[0]
        return {label: float(p) for label, p in zip(self.labels, probs)}


@lru_cache(maxsize=1)
def get_classifier() -> PCBClassifier:
    return PCBClassifier()
