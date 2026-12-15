"""Wspólna konfiguracja backendu. Wszystkie ścieżki są liczone względem tego pliku,
więc serwer działa niezależnie od katalogu, z którego go uruchomiono."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(os.environ.get("PCB_MODEL_PATH", BASE_DIR / "models" / "model.h5"))
MODEL_PATH_MOBILENETV2 = Path(os.environ.get("PCB_MODEL_PATH_MOBILENETV2", BASE_DIR / "models" / "model_MobileNetV2.h5"))
LABELS_PATH = BASE_DIR / "models" / "labels.json"

# Lista modeli dostępnych w aplikacji (wybór w interfejsie). Plik models/models.json opisuje je jawnie,
# więc losowy plik .h5 wrzucony do folderu nie staje się od razu dostępny przez API.
MODELS_DIR = BASE_DIR / "models"
MANIFEST_PATH = MODELS_DIR / "models.json"
# Model domyślny (id z models.json); bez tej zmiennej pierwszy wpis z listy.
DEFAULT_MODEL_ID = os.environ.get("PCB_DEFAULT_MODEL")

# Rozmiar wejścia modelu (wysokość, szerokość).
IMG_SIZE = (224, 224)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = int(os.environ.get("PCB_MAX_UPLOAD_MB", "10"))

# Adresy, z których przeglądarka może wywoływać API (oddzielone przecinkami).
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "PCB_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if o.strip()
]

# Klucze w odpowiedzi API (frontend używa "opencircut" - bez "i" - więc zostaje tak jak jest).
RESPONSE_KEYS = {
    "0_mouse_bite": "mouse_bite",
    "1_spur": "spur",
    "2_missing_hole": "missing_hole",
    "3_short": "short",
    "4_open_circuit": "opencircut",
    "5_spurious_copper": "spurious_copper",
}
