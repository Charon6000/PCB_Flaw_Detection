"""Ocena modelu: macierz pomyłek dla obrazów w folderach klas (np. data/testing/0_mouse_bite/*.jpg).

Używa tego samego klasyfikatora co serwer, więc wynik odpowiada temu, co zobaczy użytkownik.
Uruchom z katalogu backend:  python check_prediction.py [katalog]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config
from classifier import PCBClassifier


def check_test(path):
    clf = PCBClassifier()
    labels = clf.labels
    cm = np.zeros((len(labels), len(labels)), dtype=int)

    for image in sorted(Path(path).glob("*/*")):
        if image.suffix.lower() not in config.ALLOWED_EXTENSIONS or image.parent.name not in labels:
            continue
        probs = clf.predict(image.read_bytes())
        predicted = int(np.argmax([probs[label] for label in labels]))
        cm[labels.index(image.parent.name), predicted] += 1

    if cm.sum() == 0:
        print("No labeled images were found, nothing to plot.")
        return
    print(f"Accuracy: {np.trace(cm) / cm.sum():.3f} ({cm.sum()} images)")

    ticks = [label.split("_", 1)[-1] for label in labels]
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ticks, yticklabels=ticks)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Confusion matrix")
    plt.show()


if __name__ == "__main__":
    check_test(sys.argv[1] if len(sys.argv) > 1 else config.BASE_DIR / "data" / "testing")
