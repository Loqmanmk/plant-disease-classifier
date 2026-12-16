import pandas as pd
import tensorflow as tf

from plantdisease.pipeline import make_dataset


def test_make_dataset_batch_shape(tmp_path):
    rows = []
    for i in range(4):
        image = tf.cast(tf.random.uniform((40, 50, 3), 0, 255), tf.uint8)
        path = tmp_path / f"{i}.jpg"
        path.write_bytes(tf.io.encode_jpeg(image).numpy())
        rows.append({"path": str(path), "label_id": i % 2})

    ds = make_dataset(pd.DataFrame(rows), img_size=32, batch_size=2, training=False)
    images, labels = next(iter(ds))

    assert images.shape == (2, 32, 32, 3)
    assert labels.shape == (2,)
    assert images.dtype == tf.float32
