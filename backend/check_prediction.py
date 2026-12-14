"""Ocena modelu i porównanie z drugim modelem (np. MobileNetV2) na zbiorze testowym.

Uruchom z katalogu backend:
    python check_prediction.py [katalog] [--model sciezka/model1.h5] [--compare-model sciezka/model2.h5]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

import config


def _load_test_samples(test_dir: Path, labels: list[str]):
    samples = []
    for image_path in sorted(test_dir.glob("*/*")):
        if image_path.suffix.lower() not in config.ALLOWED_EXTENSIONS:
            continue
        true_label = image_path.parent.name
        if true_label in labels:
            samples.append((image_path, labels.index(true_label)))
    return samples


def _predict_image(model, image_path: Path, img_size):
    img = tf.keras.utils.load_img(image_path, target_size=img_size)
    arr = tf.keras.utils.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]
    return int(np.argmax(preds)), preds


def evaluate_model(model, samples, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    confidences = []
    correct_flags = []

    for image_path, true_idx in samples:
        pred_idx, preds = _predict_image(model, image_path, config.IMG_SIZE)
        cm[true_idx, pred_idx] += 1
        confidences.append(float(np.max(preds)))
        correct_flags.append(int(pred_idx == true_idx))

    overall_acc = float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0
    per_class_acc = np.array([
        cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0.0
        for i in range(num_classes)
    ])
    return {
        "cm": cm,
        "accuracy": overall_acc,
        "per_class_acc": per_class_acc,
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "correct_flags": np.array(correct_flags),
    }


def plot_reports(main_res, labels, main_name, compare_res=None, compare_name="MobileNetV2"):
    ticks = [label.split("_", 1)[-1] for label in labels]
    x = np.arange(len(ticks))

    # 1. Macierz pomyłek + skuteczność per klasa dla głównego modelu
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.heatmap(
        main_res["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=ticks,
        yticklabels=ticks,
        ax=axes[0],
    )
    axes[0].set_title(f"Macierz pomyłek — {main_name} (acc: {main_res['accuracy']:.3f})")
    axes[0].set_ylabel("Prawdziwa klasa")
    axes[0].set_xlabel("Predykcja")

    axes[1].bar(x, main_res["per_class_acc"] * 100.0, color="#2b6cb0")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ticks, rotation=35, ha="right")
    axes[1].set_ylabel("Skuteczność w klasie (%)")
    axes[1].set_title(f"Skuteczność per klasa — {main_name}")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    # 2. Porównanie z drugim modelem (np. MobileNetV2)
    if compare_res is not None:
        fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))

        width = 0.36
        axes2[0].bar(x - width / 2, main_res["per_class_acc"] * 100.0, width, label=main_name)
        axes2[0].bar(x + width / 2, compare_res["per_class_acc"] * 100.0, width, label=compare_name)
        axes2[0].set_ylim(0, 105)
        axes2[0].set_xticks(x)
        axes2[0].set_xticklabels(ticks, rotation=35, ha="right")
        axes2[0].set_ylabel("Skuteczność per klasa (%)")
        axes2[0].set_title("Porównanie skuteczności per klasa")
        axes2[0].legend()
        axes2[0].grid(axis="y", linestyle="--", alpha=0.4)

        model_names = [main_name, compare_name]
        accs = [main_res["accuracy"] * 100.0, compare_res["accuracy"] * 100.0]
        confs = [main_res["mean_confidence"] * 100.0, compare_res["mean_confidence"] * 100.0]

        mx = np.arange(len(model_names))
        axes2[1].bar(mx - 0.16, accs, width=0.32, label="Accuracy (%)")
        axes2[1].bar(mx + 0.16, confs, width=0.32, label="Śr. pewność predykcji (%)")
        axes2[1].set_ylim(0, 105)
        axes2[1].set_xticks(mx)
        axes2[1].set_xticklabels(model_names)
        axes2[1].set_ylabel("Wartość (%)")
        axes2[1].set_title("Ogólne porównanie modeli")
        axes2[1].legend()
        axes2[1].grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()

    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_dir", nargs="?", default=str(config.BASE_DIR / "data" / "testing"))
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="Ścieżka do głównego modelu (.h5/.keras)")
    parser.add_argument("--compare-model", default=None, help="Ścieżka do drugiego modelu (np. MobileNetV2)")
    args = parser.parse_args()

    labels = sorted([p.name for p in Path(args.test_dir).iterdir() if p.is_dir()]) if Path(args.test_dir).exists() else []
    if not labels:
        print("Nie znaleziono folderów klas w katalogu testowym.")
        return

    samples = _load_test_samples(Path(args.test_dir), labels)
    if not samples:
        print("Nie znaleziono obrazów testowych.")
        return

    main_model = tf.keras.models.load_model(args.model)
    main_res = evaluate_model(main_model, samples, len(labels))
    print(f"[{Path(args.model).name}] Accuracy: {main_res['accuracy']:.3f} ({len(samples)} obrazów)")

    compare_res = None
    compare_name = "Model porównawczy"
    if args.compare_model:
        compare_model = tf.keras.models.load_model(args.compare_model)
        compare_res = evaluate_model(compare_model, samples, len(labels))
        compare_name = Path(args.compare_model).stem
        print(f"[{Path(args.compare_model).name}] Accuracy: {compare_res['accuracy']:.3f} ({len(samples)} obrazów)")

    plot_reports(
        main_res=main_res,
        labels=labels,
        main_name=Path(args.model).stem,
        compare_res=compare_res,
        compare_name=compare_name,
    )


if __name__ == "__main__":
    main()