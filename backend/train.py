"""Douczanie istniejącego modelu models/model.h5.

Uruchom z katalogu backend:  python train.py [katalog_z_danymi] [liczba_epok]
"""
import sys
from pathlib import Path

import tensorflow as tf

import config
from image_prep.dataset import prepare


def train_model(path, epochs=20):
    train_ds, val_ds, _ = prepare(Path(path), config.IMG_SIZE)
    model = tf.keras.models.load_model(config.MODEL_PATH)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    model.save(config.MODEL_PATH)


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else config.BASE_DIR / "training_data"
    train_model(data, int(sys.argv[2]) if len(sys.argv) > 2 else 20)
