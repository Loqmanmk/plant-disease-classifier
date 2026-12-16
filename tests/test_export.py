import json

import numpy as np

from plantdisease.export import export_tflite
from plantdisease.model import build_model
from plantdisease.predict import Predictor


def test_tflite_matches_keras(tmp_path):
    model, _ = build_model(
        num_classes=15, img_size=64, dropout=0.3, rotation=0.1, zoom=0.1,
        contrast=0.1, weights=None,
    )
    tflite_path = export_tflite(model, tmp_path / "model.tflite", quantize=False)
    names_path = tmp_path / "class_names.json"
    names_path.write_text(json.dumps([f"class_{i}" for i in range(15)]))

    image = np.random.uniform(0, 255, (64, 64, 3)).astype("float32")
    keras_probs = model.predict(image[None], verbose=0)[0]
    tflite_probs = Predictor(tflite_path, names_path).predict_array(image)

    assert np.allclose(keras_probs, tflite_probs, atol=1e-3)
