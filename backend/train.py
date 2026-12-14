"""Douczanie istniejącego modelu (domyślnie models/model.h5) z użyciem GPU, jeśli jest dostępne.

Uruchom z katalogu backend:
    python train.py [katalog_z_danymi] [--epochs 20] [--batch-size 32]
                    [--model models/model.h5] [--output models/model_trained.h5]

Wynik trafia do osobnego pliku (--output), więc model używany przez serwer nie jest nadpisywany.
Aby go podmienić, skopiuj plik ręcznie po sprawdzeniu wyników (check_prediction.py).
"""
import argparse
from pathlib import Path

import tensorflow as tf

import config
from image_prep.dataset import prepare


def setup_gpu():
    """Wypisuje dostępne GPU i włącza dynamiczną alokację pamięci. Zwraca liczbę GPU."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # musi być ustawione przed inicjalizacją GPU
    if gpus:
        print(f"Używam GPU: {[g.name for g in gpus]}")
    else:
        print("Nie wykryto GPU - trening na CPU (patrz README: trenowanie na GPU).")
    return len(gpus)


def train_model(data_path, model_path, output_path, epochs=20, batch_size=32):
    setup_gpu()
    train_ds, val_ds, categories = prepare(Path(data_path), config.IMG_SIZE, batch_size=batch_size)

    model = tf.keras.models.load_model(model_path)
    if model.output_shape[-1] != len(categories):
        raise SystemExit(
            f"Model ma {model.output_shape[-1]} wyjść, a w {data_path} znaleziono {len(categories)} klas "
            f"({categories}). Sprawdź, czy wszystkie foldery klas są na miejscu."
        )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(output_path, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    print(f"Najlepszy model zapisano w: {output_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?", default=config.BASE_DIR / "data" / "training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default=config.MODEL_PATH)
    parser.add_argument("--output", default=config.BASE_DIR / "models" / "model_trained.h5")
    args = parser.parse_args()
    train_model(args.data, args.model, args.output, args.epochs, args.batch_size)