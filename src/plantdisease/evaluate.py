"""Evaluate the trained model on the held-out test split.

Usage: python -m plantdisease.evaluate [--model models/best.keras]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow import keras

from plantdisease.config import load_config
from plantdisease.metrics import top_confusions
from plantdisease.pipeline import make_dataset


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    """Save a row-normalized confusion matrix (each row sums to 1)."""
    normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 6},
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix (test set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    data_cfg = cfg["data"]
    models_dir = Path(cfg["artifacts"]["models_dir"])
    outputs_dir = Path(cfg["artifacts"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model or models_dir / "best.keras"

    df = pd.read_csv(data_cfg["splits_csv"])
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    class_names = list(data_cfg["classes"])
    labels = list(range(len(class_names)))

    model = keras.models.load_model(model_path)
    test_ds = make_dataset(
        test_df,
        img_size=data_cfg["img_size"],
        batch_size=data_cfg["batch_size"],
        training=False,
    )
    probs = model.predict(test_ds, verbose=1)
    y_true = test_df["label_id"].to_numpy()
    y_pred = probs.argmax(axis=1)

    report_kwargs = dict(labels=labels, target_names=class_names, zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, **report_kwargs)
    report_text = classification_report(y_true, y_pred, digits=4, **report_kwargs)
    (outputs_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    summary = {
        "n_test": int(len(test_df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }
    (outputs_dir / "metrics.json").write_text(
        json.dumps({**summary, "per_class": report}, indent=2), encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion_matrix(cm, class_names, outputs_dir / "confusion_matrix.png")

    wrong = test_df.assign(
        pred_name=[class_names[i] for i in y_pred],
        confidence=probs.max(axis=1),
    )[y_true != y_pred]
    wrong.to_csv(outputs_dir / "misclassified.csv", index=False)

    print(report_text)
    print(json.dumps(summary, indent=2))
    print("\nTop confusions (true -> predicted, count):")
    for true_name, pred_name, count in top_confusions(cm, class_names):
        print(f"  {true_name} -> {pred_name}: {count}")


if __name__ == "__main__":
    main()
