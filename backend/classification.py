"""Budowa i pierwsze trenowanie prostej sieci CNN. Zapisuje models/model.h5.

Uruchom z katalogu backend:  python classification.py [katalog_z_danymi]
"""
import sys
from pathlib import Path

from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

import config
from image_prep.dataset import prepare


def build_model(num_classes, img_size=config.IMG_SIZE):
    return Sequential([
        layers.Input(shape=(*img_size, 3)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.1),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])


if __name__ == "__main__":
    base_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.BASE_DIR / "training_data"
    train_ds, val_ds, categories = prepare(base_path, config.IMG_SIZE)

    model = build_model(len(categories))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(train_ds, validation_data=val_ds, epochs=1)
    model.save(config.MODEL_PATH)
