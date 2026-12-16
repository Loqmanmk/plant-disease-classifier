"""Inference with the exported TFLite model."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def top_predictions(
    probs: np.ndarray, class_names: list[str], top_k: int = 3
) -> dict[str, float]:
    """Return the top_k classes as {name: probability}, best first."""
    order = np.argsort(probs)[::-1][:top_k]
    return {class_names[i]: float(probs[i]) for i in order}


class Predictor:
    """Run the TFLite classifier on single images."""

    def __init__(self, tflite_path: Path, class_names_path: Path) -> None:
        self.interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        self.interpreter.allocate_tensors()
        self._input = self.interpreter.get_input_details()[0]
        self._output = self.interpreter.get_output_details()[0]
        self.img_size = int(self._input["shape"][1])
        self.class_names = json.loads(
            Path(class_names_path).read_text(encoding="utf-8")
        )

    def predict_array(self, image: np.ndarray) -> np.ndarray:
        """Class probabilities for a (img_size, img_size, 3) float array in [0, 255]."""
        batch = image[None].astype(np.float32)
        self.interpreter.set_tensor(self._input["index"], batch)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self._output["index"])[0]

    def predict_proba(self, image: Image.Image) -> np.ndarray:
        """Class probabilities for a PIL image of any size."""
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
        resized = tf.image.resize(array, (self.img_size, self.img_size)).numpy()
        return self.predict_array(resized)

    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, float]:
        return top_predictions(self.predict_proba(image), self.class_names, top_k)
