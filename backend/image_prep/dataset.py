"""Wczytywanie zbioru do trenowania (classification.py, train.py).

Obrazy zostają w skali 0-255 - tak samo, jak dostaje je model w serwerze (patrz classifier.py).
Normalizację robi warstwa Rescaling wewnątrz modelu. Etykiety są kodowane "one-hot"
(loss='categorical_crossentropy').
"""
import tensorflow as tf


def prepare(base_path, img_size=(224, 224), batch_size=32, validation_split=0.2, seed=123, val_dir=None):
    """Zwraca (train_ds, val_ds, nazwy_klas).

    Jeśli podano val_dir (np. data/validation), walidacja używa tego osobnego folderu.
    To zalecany tryb: obrazy z jednej płytki nie trafiają wtedy jednocześnie do treningu i walidacji.
    Bez val_dir zbiór base_path jest dzielony losowo (validation_split), co przy kafelkach
    z tych samych płytek zawyża wynik walidacji.
    """
    common = dict(label_mode="categorical", image_size=img_size, batch_size=batch_size)
    if val_dir is not None:
        train_ds = tf.keras.utils.image_dataset_from_directory(base_path, shuffle=True, seed=seed, **common)
        val_ds = tf.keras.utils.image_dataset_from_directory(val_dir, shuffle=False, **common)
        if train_ds.class_names != val_ds.class_names:
            raise ValueError(
                f"Foldery klas w {base_path} i {val_dir} różnią się: "
                f"{train_ds.class_names} vs {val_ds.class_names}"
            )
    else:
        split = dict(validation_split=validation_split, seed=seed, **common)
        train_ds = tf.keras.utils.image_dataset_from_directory(base_path, subset="training", **split)
        val_ds = tf.keras.utils.image_dataset_from_directory(base_path, subset="validation", **split)
    categories = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    # Trening bez cache: cache po batchowaniu zamroziłby kolejność batchy po pierwszej epoce,
    # a przy dużym zbiorze zająłby gigabajty RAM.
    return train_ds.prefetch(autotune), val_ds.cache().prefetch(autotune), categories

print(prepare("../data/trening"))
