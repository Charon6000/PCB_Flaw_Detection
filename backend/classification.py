"""Budowa i trenowanie modeli od zera: własna sieć CNN albo MobileNetV2 (transfer learning).

Uruchom z katalogu backend:
    python classification.py [katalog_z_danymi] [--arch cnn|mobilenet] [--epochs 20]
        [--batch-size 32] [--lr 0.001] [--unfreeze] [--val-dir data/validation] [--output plik.h5]

Domyślnie wynik trafia do models/model_cnn.h5 (cnn) albo models/model_MobileNetV2.h5 (mobilenet),
więc model używany przez serwer (models/model.h5) nie jest nadpisywany.
"""
import argparse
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
    from train import DEFAULT_TRAIN_DIR, fit_and_save, resolve_val_dir, setup_gpu

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?", default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--arch", choices=["cnn", "mobilenet"], default="cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze", action="store_true",
                        help="mobilenet: trenuj też bazę (fine-tuning, użyj małego --lr, np. 1e-5)")
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    setup_gpu()
    val_dir = resolve_val_dir(args.val_dir)
    print(f"Walidacja: {val_dir if val_dir else 'losowe 20% zbioru treningowego'}")
    train_ds, val_ds, categories = prepare(Path(args.data), config.IMG_SIZE, batch_size=args.batch_size, val_dir=val_dir)

    if args.arch == "cnn":
        model = build_model(len(categories))
        output = args.output or config.BASE_DIR / "models" / "model_cnn.h5"
    else:
        model = build_transfer(len(categories), trainable_base=args.unfreeze)
        output = args.output or config.MODEL_PATH_MOBILENETV2
    fit_and_save(model, train_ds, val_ds, output, args.epochs, args.lr)
