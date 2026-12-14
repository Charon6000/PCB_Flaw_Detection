"""Generowanie map ciepła Grad-CAM dla modeli klasyfikacji defektów PCB."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

import config


def find_last_conv_layer(model: tf.keras.Model, img_size: Tuple[int, int] = tuple(config.IMG_SIZE)) -> tf.keras.layers.Layer:
    """Znajduje ostatnią warstwę zwracającą 4D feature mapę (w tym wewnątrz podmodeli)."""
    # Wymuszenie inicjalizacji kształtów tensorów po wczytaniu modelu
    if not getattr(model, "built", False) or not getattr(model, "outputs", None):
        dummy = tf.zeros((1, img_size[0], img_size[1], 3), dtype=tf.float32)
        model(dummy, training=False)

    last_4d: Optional[tf.keras.layers.Layer] = None
    seen_names: list[str] = []

    def _walk(layer: tf.keras.layers.Layer) -> None:
        nonlocal last_4d
        seen_names.append(f"{layer.name} ({layer.__class__.__name__})")

        if isinstance(layer, tf.keras.Model):
            for sub in layer.layers:
                _walk(sub)
            return

        out = getattr(layer, "output", None)
        shape = getattr(out, "shape", None) if out is not None else getattr(layer, "output_shape", None)
        if shape is not None and len(shape) == 4:
            last_4d = layer

    _walk(model)
    if last_4d is None:
        layers_preview = ", ".join(seen_names[-15:])
        raise ValueError(
            f"Nie znaleziono warstwy 4D odpowiedniej dla Grad-CAM. "
            f"Ostatnie warstwy w modelu: {layers_preview}"
        )
    return last_4d


def _forward_with_conv(model: tf.keras.Model, x: tf.Tensor, target_layer: tf.keras.layers.Layer):
    """Przepuszcza dane przez model warstwa po warstwie i zwraca (aktywacje warstwy docelowej, wyjście modelu).

    Działa dla modeli o liniowym układzie warstw (obie architektury z classification.py), także gdy
    warstwa docelowa leży wewnątrz zagnieżdżonego podmodelu (np. bazy MobileNetV2).
    Wyjście modelu liczone jest do końca, więc gradient dotyczy wyniku konkretnej klasy.
    """
    conv = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.Model) and layer is not target_layer and target_layer in layer.layers:
            sub = tf.keras.Model(layer.input, [target_layer.output, layer.output])
            conv, x = sub(x, training=False)
        else:
            x = layer(x, training=False)
            if layer is target_layer:
                conv = x
    if conv is None:
        raise ValueError(f"Warstwa {target_layer.name} nie występuje w modelu.")
    return conv, x


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    class_index: Optional[int] = None,
    layer_name: Optional[str] = None,
    target_layer: Optional[tf.keras.layers.Layer] = None,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Liczy znormalizowaną mapę ciepła Grad-CAM w zakresie [0.0, 1.0].

    Args:
        model: Wczytany model Keras.
        img_array: Tablica o kształcie (1, H, W, 3) lub (H, W, 3) typu float32, w skali 0-255.
        class_index: Indeks klasy (domyślnie klasa o najwyższym prawdopodobieństwie).
        layer_name: Opcjonalna nazwa konkretnej warstwy konwolucyjnej.
        target_layer: Opcjonalnie gotowa warstwa docelowa (serwer znajduje ją raz i używa ponownie).

    Returns:
        (heatmap_2d, predicted_class_index, probabilities)
    """
    img_batch = np.expand_dims(img_array, axis=0) if img_array.ndim == 3 else img_array
    img_tensor = tf.cast(img_batch, tf.float32)

    if target_layer is None:
        if layer_name is not None:
            target_layer = model.get_layer(layer_name)
        else:
            target_layer = find_last_conv_layer(model)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = _forward_with_conv(model, img_tensor, target_layer)
        probs = predictions[0].numpy()
        pred_idx = int(np.argmax(probs)) if class_index is None else int(class_index)
        class_score = predictions[:, pred_idx]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradient względem mapy cech wyniósł None. Sprawdź warstwę docelową.")

    # Średnia ważona kanałów po wymiarach przestrzennych (H, W)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.nn.relu(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)).numpy()

    max_val = float(np.max(heatmap))
    if max_val > 0.0:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    return heatmap.astype(np.float32), pred_idx, probs


def _jet(values: np.ndarray) -> np.ndarray:
    """Paleta 'jet' (niebieski -> czerwony) dla wartości 0-1; zwraca tablicę (..., 3) w zakresie 0-1."""
    r = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def render_gradcam_overlay(
    original_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    max_side: Optional[int] = None,
) -> Image.Image:
    """Nakłada mapę ciepła na obraz i zwraca wynik jako obraz PIL (bez zapisu na dysk).

    max_side: opcjonalnie zmniejsza obraz tak, by dłuższy bok miał co najwyżej tyle pikseli
    (zmniejsza rozmiar odpowiedzi API).
    """
    img = original_img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.BILINEAR)

    heatmap_pil = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)).resize(
        img.size, Image.Resampling.BILINEAR
    )
    heat = np.asarray(heatmap_pil, dtype=np.float32) / 255.0
    overlay = (1.0 - alpha) * (np.asarray(img, dtype=np.float32) / 255.0) + alpha * _jet(heat)
    return Image.fromarray(np.uint8(np.clip(overlay, 0.0, 1.0) * 255.0))


def save_gradcam_overlay(
    original_img: Image.Image,
    heatmap: np.ndarray,
    output_path: Path,
    alpha: float = 0.45,
) -> Path:
    """Wersja dla wiersza poleceń: zapisuje nakładkę do pliku."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_gradcam_overlay(original_img, heatmap, alpha).save(output_path)
    return output_path


def run_gradcam_cli(
    image_path: Path,
    model_path: Path,
    output_dir: Path,
    img_size: Tuple[int, int],
    class_index: Optional[int] = None,
    layer_name: Optional[str] = None,
) -> None:
    model = tf.keras.models.load_model(model_path, compile=False)
    from classifier import PCBClassifier  # ten sam preprocessing co w serwerze i w treningu

    pil_img = Image.open(image_path).convert("RGB")
    arr = PCBClassifier.preprocess(Path(image_path).read_bytes())[0]

    heatmap, pred_idx, probs = compute_gradcam_heatmap(
        model=model,
        img_array=arr,
        class_index=class_index,
        layer_name=layer_name,
    )

    out_file = output_dir / f"{image_path.stem}_{model_path.stem}_class{pred_idx}_gradcam.png"
    save_gradcam_overlay(pil_img, heatmap, out_file)

    top_prob = float(probs[pred_idx]) if pred_idx < len(probs) else 0.0
    print(f"Zapisano Grad-CAM: {out_file} | klasa={pred_idx} (p={top_prob:.3f})")


def main() -> None:
    default_results = Path(config.BASE_DIR) / "results" / "gradcam"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Ścieżka do zdjęcia płytki PCB")
    parser.add_argument("--model", type=Path, default=Path(config.MODEL_PATH), help="Ścieżka do modelu")
    parser.add_argument("--output-dir", type=Path, default=default_results, help="Katalog wyjściowy")
    parser.add_argument("--layer", type=str, default=None, help="Opcjonalna nazwa warstwy conv")
    parser.add_argument("--class-idx", type=int, default=None, help="Wymuszony indeks klasy")
    args = parser.parse_args()

    run_gradcam_cli(
        image_path=args.image,
        model_path=args.model,
        output_dir=args.output_dir,
        img_size=tuple(config.IMG_SIZE),
        class_index=args.class_idx,
        layer_name=args.layer,
    )


if __name__ == "__main__":
    main()