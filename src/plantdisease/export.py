"""Export the trained model to TFLite and verify it against the Keras model.

Usage: python -m plantdisease.export [--no-quantize] [--n-check 100]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from plantdisease.config import load_config
from plantdisease.model import split_base_head
from plantdisease.pipeline import load_image, make_dataset
from plantdisease.predict import Predictor

MIN_AGREEMENT = 0.98


def build_inference_model(model: keras.Model) -> keras.Model:
    """Rebuild the model without the (training-only) augmentation layers."""
    base, head = split_base_head(model)
    inputs = keras.Input(shape=model.input_shape[1:])
    x = base(inputs, training=False)
    for layer in head:
        x = layer(x)
    return keras.Model(inputs, x, name="plant_disease_inference")


def export_tflite(model: keras.Model, out_path: Path, quantize: bool = True) -> Path:
    """Convert the inference model to a .tflite file."""
    inference_model = build_inference_model(model)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        saved_dir = Path(tmp) / "saved_model"
        inference_model.export(str(saved_dir))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--n-check", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config()
    data_cfg = cfg["data"]
    models_dir = Path(cfg["artifacts"]["models_dir"])
    tflite_path = models_dir / "plant_disease.tflite"

    model = keras.models.load_model(models_dir / "best.keras")
    export_tflite(model, tflite_path, quantize=not args.no_quantize)
    keras_mb = (models_dir / "best.keras").stat().st_size / 1e6
    tflite_mb = tflite_path.stat().st_size / 1e6
    print(f"Keras: {keras_mb:.1f} MB -> TFLite: {tflite_mb:.1f} MB")

    # Parity check on real test images.
    df = pd.read_csv(data_cfg["splits_csv"])
    sample = (
        df[df["split"] == "test"]
        .sample(args.n_check, random_state=cfg["seed"])
        .reset_index(drop=True)
    )
    dataset = make_dataset(
        sample,
        img_size=data_cfg["img_size"],
        batch_size=data_cfg["batch_size"],
        training=False,
    )
    keras_probs = model.predict(dataset, verbose=0)

    predictor = Predictor(tflite_path, models_dir / "class_names.json")
    tflite_probs = np.stack(
        [
            predictor.predict_array(load_image(path, data_cfg["img_size"]).numpy())
            for path in sample["path"]
        ]
    )

    agreement = float((keras_probs.argmax(1) == tflite_probs.argmax(1)).mean())
    max_diff = float(np.abs(keras_probs - tflite_probs).max())
    print(f"Prediction agreement: {agreement:.1%} | max probability diff: {max_diff:.4f}")
    if agreement < MIN_AGREEMENT:
        print("WARNING: TFLite model diverges from Keras, try --no-quantize.")
        sys.exit(1)


if __name__ == "__main__":
    main()
