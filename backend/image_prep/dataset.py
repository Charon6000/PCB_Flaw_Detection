"""Wczytywanie zbioru do trenowania prostego modelu CNN (classification.py, train.py).

Obrazy zostają w skali 0-255 - tak samo, jak dostaje je model w serwerze (patrz classifier.py).
Etykiety są kodowane "one-hot" (loss='categorical_crossentropy').
"""
import tensorflow as tf


def prepare(base_path, img_size=(224, 224), batch_size=32, validation_split=0.2, seed=123):
    common = dict(
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        validation_split=validation_split,
        seed=seed,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(base_path, subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(base_path, subset="validation", **common)
    categories = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    return train_ds.cache().prefetch(autotune), val_ds.cache().prefetch(autotune), categories
