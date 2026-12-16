"""Two-stage training: train the head, then fine-tune the top of the base.

Usage:
    python -m plantdisease.train            # full training
    python -m plantdisease.train --smoke    # tiny run to validate the pipeline
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tensorflow import keras

from plantdisease.config import load_config
from plantdisease.data import class_weights
from plantdisease.model import build_model, compile_model, unfreeze_top_layers
from plantdisease.pipeline import make_dataset


def make_callbacks(checkpoint_path: Path, cb_cfg: dict) -> list[keras.callbacks.Callback]:
    """Checkpoint the best model, stop early and reduce the LR on plateau."""
    return [
        keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cb_cfg["early_stopping_patience"],
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=cb_cfg["lr_factor"],
            patience=cb_cfg["lr_patience"],
        ),
    ]


def save_history(history: keras.callbacks.History, path: Path) -> None:
    pd.DataFrame(history.history).to_csv(path, index_label="epoch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="tiny 1-epoch run")
    args = parser.parse_args()

    cfg = load_config()
    data_cfg, train_cfg = cfg["data"], cfg["training"]
    model_cfg, cb_cfg = cfg["model"], cfg["callbacks"]
    keras.utils.set_random_seed(cfg["seed"])

    models_dir = Path(cfg["artifacts"]["models_dir"])
    outputs_dir = Path(cfg["artifacts"]["outputs_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_cfg["splits_csv"])
    head_epochs = train_cfg["head_epochs"]
    finetune_epochs = train_cfg["finetune_epochs"]
    if args.smoke:
        df = df.groupby("split").head(40)
        head_epochs = finetune_epochs = 1

    class_names = list(data_cfg["classes"])
    num_classes = len(class_names)
    (models_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )

    parts = {name: part for name, part in df.groupby("split")}
    ds_args = dict(img_size=data_cfg["img_size"], batch_size=data_cfg["batch_size"])
    train_ds = make_dataset(parts["train"], training=True, seed=cfg["seed"], **ds_args)
    val_ds = make_dataset(parts["val"], training=False, **ds_args)
    weights = class_weights(parts["train"]["label_id"].to_numpy(), num_classes)

    model, base = build_model(
        num_classes=num_classes,
        img_size=data_cfg["img_size"],
        dropout=model_cfg["dropout"],
        rotation=model_cfg["rotation"],
        zoom=model_cfg["zoom"],
        contrast=model_cfg["contrast"],
    )

    # Stage 1: train the classification head, base frozen.
    compile_model(model, train_cfg["head_lr"])
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=weights,
        callbacks=make_callbacks(models_dir / "head.keras", cb_cfg),
    )
    save_history(history, outputs_dir / "history_head.csv")

    # Stage 2: fine-tune the top layers with a much lower learning rate.
    unfreeze_top_layers(base, train_cfg["unfreeze_layers"])
    compile_model(model, train_cfg["finetune_lr"])
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=weights,
        callbacks=make_callbacks(models_dir / "best.keras", cb_cfg),
    )
    save_history(history, outputs_dir / "history_finetune.csv")
    print(f"Best model saved to {models_dir / 'best.keras'}")


if __name__ == "__main__":
    main()
