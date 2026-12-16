"""tf.data input pipeline."""
import pandas as pd
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def make_dataset(
    df: pd.DataFrame,
    img_size: int,
    batch_size: int,
    training: bool,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a batched (image, label_id) dataset from a split DataFrame.

    Images are resized to (img_size, img_size) and kept as float32 in [0, 255],
    which is what Keras EfficientNet expects.
    """

    def load(path, label):
        image = tf.io.decode_image(
            tf.io.read_file(path), channels=3, expand_animations=False
        )
        image = tf.image.resize(image, (img_size, img_size))
        return image, label

    ds = tf.data.Dataset.from_tensor_slices(
        (df["path"].to_numpy(), df["label_id"].to_numpy())
    )
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
