"""tf.data input pipeline."""
import pandas as pd
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_image(path: str, img_size: int) -> tf.Tensor:
    """Decode an image file and resize it to (img_size, img_size).

    The result is float32 in [0, 255], which is what Keras EfficientNet expects.
    """
    image = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False
    )
    return tf.image.resize(image, (img_size, img_size))


def make_dataset(
    df: pd.DataFrame,
    img_size: int,
    batch_size: int,
    training: bool,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a batched (image, label_id) dataset from a split DataFrame."""

    def load(path, label):
        return load_image(path, img_size), label

    ds = tf.data.Dataset.from_tensor_slices(
        (df["path"].to_numpy(), df["label_id"].to_numpy())
    )
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
