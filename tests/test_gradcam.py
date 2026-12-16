import numpy as np
import tensorflow as tf

from plantdisease.gradcam import compute_gradcam, split_model
from plantdisease.model import build_model


def test_gradcam_returns_normalized_heatmap():
    model, _ = build_model(
        num_classes=15, img_size=64, dropout=0.3, rotation=0.1, zoom=0.1,
        contrast=0.1, weights=None,
    )
    conv_model, head = split_model(model)
    image = tf.random.uniform((64, 64, 3), 0, 255)

    cam, class_index, probs = compute_gradcam(conv_model, head, image)

    assert cam.ndim == 2
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    assert 0 <= class_index < 15
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
