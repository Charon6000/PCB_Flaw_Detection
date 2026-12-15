"""Douczanie istniejącego modelu (domyślnie models/model.h5) z użyciem GPU, jeśli jest dostępne.

Uruchom z katalogu backend:
    python train.py [katalog_z_danymi] [--val-dir data/validation] [--epochs 20] [--batch-size 32]
                    [--lr 0.001] [--model models/model.h5] [--output models/model_trained.h5]

Wynik trafia do osobnego pliku (--output), więc model używany przez serwer nie jest nadpisywany.
Aby go podmienić, skopiuj plik ręcznie po sprawdzeniu wyników (check_prediction.py).
"""
import argparse
from pathlib import Path

import os
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
os.environ["TF_JIT_PROFILING"] = "false"

import tensorflow as tf

import config
from image_prep.dataset import prepare

DEFAULT_TRAIN_DIR = config.BASE_DIR / "data" / "training"
DEFAULT_VAL_DIR = config.BASE_DIR / "data" / "validation"


def setup_gpu(memory_limit_mb=8192):
    """Wypisuje dostępne GPU i włącza dynamiczną alokację pamięci. Zwraca liczbę GPU."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            tf.config.set_logical_device_configuration(
                gpus[0],
                [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)]
            )
            print(f"Używam GPU: {[g.name for g in gpus]} (limit: {memory_limit_mb} MB)")
        except RuntimeError as e:
            print(f"Nie udało się ustawić limitu GPU: {e}")
    else:
        print("Nie wykryto GPU - trening na CPU (patrz README: trenowanie na GPU).")
    return len(gpus)


def resolve_val_dir(val_dir):
    """Zwraca folder walidacji: podany, a jeśli nie podano - data/validation, o ile istnieje."""
    if val_dir is not None:
        return Path(val_dir)
    return DEFAULT_VAL_DIR if DEFAULT_VAL_DIR.exists() else None


def fit_and_save(model, train_ds, val_ds, output_path, epochs=20, learning_rate=1e-3):
    """Kompiluje i trenuje model, zapisując do output_path wersję z najlepszym val_loss."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(output_path, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    print(f"Najlepszy model zapisano w: {output_path}")
    return history


def train_model(data_path, model_path, output_path, epochs=20, batch_size=7, val_dir=None, learning_rate=1e-3):
    setup_gpu()
    val_dir = resolve_val_dir(val_dir)
    print(f"Walidacja: {val_dir if val_dir else 'losowe 20% zbioru treningowego'}")
    train_ds, val_ds, categories = prepare(Path(data_path), config.IMG_SIZE, batch_size=batch_size, val_dir=val_dir)

    model = tf.keras.models.load_model(model_path)
    if model.output_shape[-1] != len(categories):
        raise SystemExit(
            f"Model ma {model.output_shape[-1]} wyjść, a w {data_path} znaleziono {len(categories)} klas "
            f"({categories}). Sprawdź, czy wszystkie foldery klas są na miejscu."
        )
    return fit_and_save(model, train_ds, val_ds, output_path, epochs, learning_rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?", default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--val-dir", default=None, help="folder walidacji (domyślnie data/validation, jeśli istnieje)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model", default=config.MODEL_PATH)
    parser.add_argument("--output", default=config.BASE_DIR / "models" / "model_trained.h5")
    args = parser.parse_args()
    train_model(args.data, args.model, args.output, args.epochs, args.batch_size, args.val_dir, args.lr)
