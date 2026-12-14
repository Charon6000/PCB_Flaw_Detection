"""Budowa i pierwsze trenowanie prostej sieci CNN. Zapisuje models/model.h5.

Uruchom z katalogu backend:  python classification.py [katalog_z_danymi]
"""
import sys
from pathlib import Path

from tensorflow.keras import layers, models
from tensorflow.keras.models import Sequential
import tensorflow as tf

import config
from image_prep.dataset import prepare


def augmentation():
    return Sequential(
        [layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1), layers.RandomZoom(0.1)],
        name="augmentation")

def conv_block(x, filters, dropout=0.15):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    if dropout > 0:
        x = layers.SpatialDropout2D(dropout)(x)
    return x


def build_model(num_classes, img_size=config.IMG_SIZE, filters=(32, 64, 128, 256), dense=128, dropout=0.15):
    inputs = layers.Input(shape=(*img_size, 3))
    x = augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)

    for f in filters:
        x = conv_block(x, f, dropout=dropout)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="pcb_cnn")

# MobileNetV2 dla porównania z modelem
def build_transfer(num_classes, img_size=config.IMG_SIZE, trainable_base=False):
    base = tf.keras.applications.MobileNetV2(input_shape=(*img_size, 3), include_top=False, weights="imagenet")
    base.trainable = trainable_base
    inputs = layers.Input(shape=(*img_size, 3))
    x = augmentation()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)   # to samo, co preprocess_input MobileNetV2
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return models.Model(inputs, layers.Dense(num_classes, activation="softmax")(x))


if __name__ == "__main__":
    base_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.BASE_DIR / "data" / "training"
    train_ds, val_ds, categories = prepare(base_path, config.IMG_SIZE)

    print("Training custom model")
    model = build_model(len(categories))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(train_ds, validation_data=val_ds, epochs=1)
    model.save(config.MODEL_PATH)


    # print("Training custom MobileNetV2")
    # model = build_transfer(len(categories))
    # model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    # model.fit(train_ds, validation_data=val_ds, epochs=1)
    # model.save(config.MODEL_PATH_MOBILENETV2)