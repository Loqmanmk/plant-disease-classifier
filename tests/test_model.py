import numpy as np
from tensorflow.keras import layers

from plantdisease.model import build_model, unfreeze_top_layers

PARAMS = dict(
    num_classes=15, img_size=64, dropout=0.3, rotation=0.1, zoom=0.1,
    contrast=0.1, weights=None,
)


def test_output_shape_and_frozen_base():
    model, base = build_model(**PARAMS)
    probs = model.predict(np.zeros((2, 64, 64, 3), dtype="float32"), verbose=0)
    assert probs.shape == (2, 15)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert not base.trainable


def test_unfreeze_keeps_batchnorm_frozen():
    _, base = build_model(**PARAMS)
    unfreeze_top_layers(base, n_layers=40)
    trainable = [layer for layer in base.layers if layer.trainable]
    assert len(trainable) > 0
    assert not any(isinstance(layer, layers.BatchNormalization) for layer in trainable)
