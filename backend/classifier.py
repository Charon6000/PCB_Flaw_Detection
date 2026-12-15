"""Klasyfikator wad PCB: model jest wczytywany raz, a obraz czytany z pamięci."""
import io
import json
import threading

import numpy as np
from PIL import Image, UnidentifiedImageError

import config
import registry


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
        self._gradcam_layer = None  # warstwa dla Grad-CAM, wyszukiwana raz przy pierwszym użyciu

    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("file is not a valid image") from exc
        # Model jest trenowany przez image_dataset_from_directory, które zmniejsza obrazy przez
        # tf.image.resize (bilinear, bez antyaliasingu). Używamy dokładnie tego samego, żeby
        # obrazy w trenowaniu i w serwerze były przetwarzane identycznie.
        # Piksele zostają w skali 0-255 (normalizacja jest warstwą Rescaling wewnątrz modelu).
        import tensorflow as tf

        arr = np.asarray(img, dtype="float32")[np.newaxis]
        return tf.image.resize(arr, config.IMG_SIZE, method="bilinear").numpy()

    def predict(self, image_bytes: bytes) -> dict:
        """Zwraca {nazwa_klasy: prawdopodobieństwo} w kolejności klas z labels.json."""
        x = self.preprocess(image_bytes)
        with self._lock:
            probs = self.model.predict(x, verbose=0)[0]
        return {label: float(p) for label, p in zip(self.labels, probs)}

    def predict_with_gradcam(self, image_bytes: bytes, max_side: int = 800):
        """Zwraca (prawdopodobieństwa, nakładka Grad-CAM jako obraz PIL) w jednym przejściu przez sieć.

        Mapa dotyczy klasy o najwyższym prawdopodobieństwie. Nakładka ma dłuższy bok co najwyżej max_side px.
        """
        from gradcam import compute_gradcam_heatmap, find_last_conv_layer, render_gradcam_overlay

        x = self.preprocess(image_bytes)
        original = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        with self._lock:
            if self._gradcam_layer is None:
                self._gradcam_layer = find_last_conv_layer(self.model)
            heatmap, _, probs = compute_gradcam_heatmap(self.model, x, target_layer=self._gradcam_layer)
        if len(probs) != len(self.labels):
            raise RuntimeError(f"Model ma {len(probs)} wyjść, a labels.json {len(self.labels)} klas.")
        overlay = render_gradcam_overlay(original, heatmap, max_side=max_side)
        return {label: float(p) for label, p in zip(self.labels, probs)}, overlay


_cache = {}
_cache_lock = threading.Lock()


def get_classifier(model_id=None) -> PCBClassifier:
    """Zwraca klasyfikator dla modelu o danym id (domyślnie: model domyślny).

    Każdy model jest wczytywany leniwie, przy pierwszym użyciu, i zostaje w pamięci.
    Rzuca registry.UnknownModelError dla nieznanego id oraz registry.ModelFileMissingError,
    gdy plik modelu nie istnieje.
    """
    info = registry.get_model_info(model_id)
    with _cache_lock:
        clf = _cache.get(info.id)
        if clf is None:
            if not info.path.exists():
                raise registry.ModelFileMissingError(f"model file not found: {info.path.name}")
            clf = PCBClassifier(model_path=info.path)
            _cache[info.id] = clf
    return clf
