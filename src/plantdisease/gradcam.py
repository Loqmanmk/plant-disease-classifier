"""Grad-CAM visualisation of what the model looks at.

Usage:
    python -m plantdisease.gradcam            # one test image per class
    python -m plantdisease.gradcam --errors   # most confident misclassifications
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from plantdisease.config import load_config
from plantdisease.pipeline import load_image

LAST_CONV_LAYER = "top_activation"
N_COLUMNS = 5


def split_model(model: keras.Model) -> tuple[keras.Model, list[keras.layers.Layer]]:
    """Split the classifier into (base up to last conv activation, head layers)."""
    base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    conv_model = keras.Model(base.inputs, base.get_layer(LAST_CONV_LAYER).output)
    head = model.layers[model.layers.index(base) + 1 :]
    return conv_model, head


def compute_gradcam(
    conv_model: keras.Model, head: list[keras.layers.Layer], image: tf.Tensor
) -> tuple[np.ndarray, int, np.ndarray]:
    """Return (heatmap in [0, 1], predicted class index, class probabilities)."""
    conv_out = conv_model(tf.expand_dims(image, 0), training=False)
    with tf.GradientTape() as tape:
        tape.watch(conv_out)
        x = conv_out
        for layer in head:
            x = layer(x, training=False)
        class_index = int(tf.argmax(x[0]))
        score = x[0, class_index]

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, class_index, x[0].numpy()


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend the upsampled heatmap onto the image (image in [0, 255])."""
    height, width = image.shape[:2]
    cam_resized = tf.image.resize(cam[..., None], (height, width)).numpy()[..., 0]
    heat = plt.get_cmap("jet")(cam_resized)[..., :3]
    return np.clip((1 - alpha) * image / 255.0 + alpha * heat, 0, 1)


def select_samples(
    test_df: pd.DataFrame, errors_csv: Path, errors: bool, seed: int
) -> pd.DataFrame:
    """Pick one image per class, or the most confident misclassifications."""
    if errors:
        wrong = pd.read_csv(errors_csv)
        return wrong.sort_values("confidence", ascending=False).head(15)
    return test_df.groupby("label_id").sample(1, random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    data_cfg = cfg["data"]
    models_dir = Path(cfg["artifacts"]["models_dir"])
    outputs_dir = Path(cfg["artifacts"]["outputs_dir"])
    class_names = list(data_cfg["classes"])

    df = pd.read_csv(data_cfg["splits_csv"])
    test_df = df[df["split"] == "test"]
    samples = select_samples(
        test_df, outputs_dir / "misclassified.csv", args.errors, cfg["seed"]
    )
    if samples.empty:
        print("No samples to display.")
        return

    model = keras.models.load_model(models_dir / "best.keras")
    conv_model, head = split_model(model)

    n_rows = math.ceil(len(samples) / N_COLUMNS)
    fig, axes = plt.subplots(n_rows, N_COLUMNS, figsize=(3.2 * N_COLUMNS, 3.4 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for ax, (_, row) in zip(axes, samples.iterrows()):
        image = load_image(row["path"], data_cfg["img_size"])
        cam, pred_index, probs = compute_gradcam(conv_model, head, image)
        correct = class_names[pred_index] == row["label_name"]
        ax.imshow(overlay(image.numpy(), cam))
        ax.set_title(
            f"{row['label_name']}\n-> {class_names[pred_index]} ({probs[pred_index]:.0%})",
            fontsize=7,
            color="green" if correct else "red",
        )

    fig.tight_layout()
    out_name = "gradcam_errors.png" if args.errors else "gradcam_grid.png"
    fig.savefig(outputs_dir / out_name, dpi=150)
    print(f"Saved {outputs_dir / out_name}")


if __name__ == "__main__":
    main()
