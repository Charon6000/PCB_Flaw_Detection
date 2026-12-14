import numpy as np
import tensorflow as tf
from PIL import Image

import config
from classifier import PCBClassifier


def test_server_preprocess_matches_training_pipeline(tmp_path):
    """Serwer musi zmniejszać obrazy tak samo jak image_dataset_from_directory przy treningu."""
    rng = np.random.default_rng(0)
    class_dir = tmp_path / "0_mouse_bite"
    class_dir.mkdir()
    path = class_dir / "a.png"  # PNG: bezstratny, więc różnice nie wynikają z dekodera JPEG
    Image.fromarray((rng.random((300, 420, 3)) * 255).astype("uint8")).save(path)

    ds = tf.keras.utils.image_dataset_from_directory(
        tmp_path, image_size=config.IMG_SIZE, batch_size=1, label_mode="categorical", shuffle=False)
    train_pixels = next(iter(ds))[0].numpy()
    server_pixels = PCBClassifier.preprocess(path.read_bytes())
    np.testing.assert_allclose(train_pixels, server_pixels, atol=1e-3)
