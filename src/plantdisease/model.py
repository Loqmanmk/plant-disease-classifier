"""EfficientNetB2 transfer-learning model."""
from tensorflow import keras
from tensorflow.keras import layers


def build_model(
    num_classes: int,
    img_size: int,
    dropout: float,
    rotation: float,
    zoom: float,
    contrast: float,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, keras.Model]:
    """Build the classifier and return (model, base) with the base frozen.

    Inputs are float images in [0, 255]; EfficientNet rescales internally.
    Augmentation layers only act during training.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(rotation)(x)
    x = layers.RandomZoom(zoom)(x)
    x = layers.RandomContrast(contrast)(x)

    base = keras.applications.EfficientNetB2(
        include_top=False,
        weights=weights,
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="plant_disease_effnetb2")
    return model, base


def compile_model(model: keras.Model, learning_rate: float) -> None:
    """Compile with Adam and sparse categorical cross-entropy."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def unfreeze_top_layers(base: keras.Model, n_layers: int) -> None:
    """Unfreeze the last n_layers of the base, keeping BatchNorm frozen.

    The model must be recompiled afterwards for the change to take effect.
    """
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def split_base_head(model: keras.Model) -> tuple[keras.Model, list[layers.Layer]]:
    """Return (EfficientNet base, layers applied after it) from a built model."""
    base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    return base, model.layers[model.layers.index(base) + 1 :]
