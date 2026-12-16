"""Evaluate the PlantVillage model on in-the-field photos (PlantDoc).

The model is trained on lab photos with plain backgrounds. This script measures
how it does on real photos (cluttered backgrounds, several leaves, varied light)
and writes metrics, a confusion matrix, Grad-CAM examples of failures and a
short report in French.

Usage:
    python -m plantdisease.field_eval                       # config defaults
    python -m plantdisease.field_eval --data-dir data/plantdoc --tta
    python -m plantdisease.field_eval --out docs/results/field --tta
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

from plantdisease.config import load_config
from plantdisease.field_data import (
    build_field_dataframe,
    crop_of,
    group_accuracy,
    is_healthy,
    unmapped_classes,
)
from plantdisease.gradcam import compute_gradcam, overlay, split_model
from plantdisease.metrics import top_confusions
from plantdisease.pipeline import load_image, make_dataset

PLANTVILLAGE_METRICS = Path("docs/results/metrics.json")
TTA_CROP = 0.8
N_GRADCAM = 15


def tta_views(images: tf.Tensor) -> list[tf.Tensor]:
    """Views averaged by test-time augmentation: original, mirror, centre zoom."""
    size = tf.shape(images)[1:3]
    zoomed = tf.image.resize(tf.image.central_crop(images, TTA_CROP), size)
    return [images, tf.image.flip_left_right(images), zoomed]


def predict_probs(
    model: keras.Model, df: pd.DataFrame, img_size: int, batch_size: int, tta: bool
) -> np.ndarray:
    """Class probabilities for every row of df, optionally averaged over TTA views."""
    ds = make_dataset(df, img_size=img_size, batch_size=batch_size, training=False)
    batches = []
    for images, _ in ds:
        views = tta_views(images) if tta else [images]
        probs = [model(view, training=False).numpy() for view in views]
        batches.append(np.mean(probs, axis=0))
    return np.concatenate(batches) if batches else np.zeros((0, model.output_shape[-1]))


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    top = np.argsort(probs, axis=1)[:, ::-1][:, :k]
    return float(np.mean([t in row for t, row in zip(y_true, top)]))


def summarize(
    y_true: np.ndarray, probs: np.ndarray, class_names: list[str], present: list[int]
) -> dict:
    """Headline metrics on the field set."""
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = y_true == y_pred
    absent = sorted(set(range(len(class_names))) - set(present))
    return {
        "n_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
        ),
        "top3_accuracy": top_k_accuracy(y_true, probs, 3),
        "crop_accuracy": group_accuracy(y_true, y_pred, class_names, crop_of),
        "healthy_vs_diseased_accuracy": group_accuracy(
            y_true, y_pred, class_names, is_healthy
        ),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "mean_confidence_wrong": float(confidence[~correct].mean()) if (~correct).any() else None,
        "share_wrong_with_confidence_over_90": float(np.mean(confidence[~correct] > 0.9))
        if (~correct).any()
        else None,
        "share_predicted_as_class_without_field_images": float(np.isin(y_pred, absent).mean()),
    }


def plot_rect_confusion(
    cm: np.ndarray, row_names: list[str], col_names: list[str], path: Path
) -> None:
    """Row-normalized confusion matrix; rows = field classes, cols = all model classes."""
    normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Oranges",
        xticklabels=col_names,
        yticklabels=row_names,
        annot_kws={"size": 6},
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (PlantDoc)")
    ax.set_title("Normalized confusion matrix (field photos, PlantDoc)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gradcam_errors(
    model: keras.Model, wrong: pd.DataFrame, class_names: list[str], img_size: int, path: Path
) -> None:
    """Grad-CAM of the most confident mistakes: where the model looked when wrong."""
    samples = wrong.sort_values("confidence", ascending=False).head(N_GRADCAM)
    if samples.empty:
        return
    conv_model, head = split_model(model)
    n_cols = 5
    n_rows = math.ceil(len(samples) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.4 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, row) in zip(axes, samples.iterrows()):
        image = load_image(row["path"], img_size)
        cam, pred_index, probs = compute_gradcam(conv_model, head, image)
        ax.imshow(overlay(image.numpy(), cam))
        ax.set_title(
            f"{row['label_name']}\n-> {class_names[pred_index]} ({probs[pred_index]:.0%})",
            fontsize=7,
            color="red",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pct(value) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.1%}".replace(".", ",")


def write_report_fr(
    path: Path,
    summary: dict,
    report: dict,
    counts: pd.Series,
    missing: list[str],
    confusions: list[tuple[str, str, int]],
    plantvillage: dict | None,
    tta: bool,
) -> None:
    """Short French write-up of the field results, next to the figures."""
    pv_acc = plantvillage["accuracy"] if plantvillage else None
    lines = [
        "# Résultats sur photos réelles (PlantDoc)",
        "",
        "Fichier généré par `python -m plantdisease.field_eval`"
        + (" avec TTA." if tta else "."),
        "",
        "| Mesure | PlantVillage (test, labo) | PlantDoc (terrain) |",
        "|---|---|---|",
        f"| Images | {plantvillage['n_test'] if plantvillage else 'n/a'} | {summary['n_images']} |",
        f"| Exactitude (accuracy) | {_pct(pv_acc)} | **{_pct(summary['accuracy'])}** |",
        f"| F1 macro | {_pct(plantvillage['macro_f1']) if plantvillage else 'n/a'} | {_pct(summary['macro_f1'])} |",
        f"| Top-3 | n/a | {_pct(summary['top3_accuracy'])} |",
        f"| Bonne plante (tomate / pomme de terre / poivron) | n/a | {_pct(summary['crop_accuracy'])} |",
        f"| Sain ou malade correct | n/a | {_pct(summary['healthy_vs_diseased_accuracy'])} |",
        "",
        f"Confiance moyenne quand le modèle a raison : {_pct(summary['mean_confidence_correct'])}, "
        f"quand il a tort : {_pct(summary['mean_confidence_wrong'])}. "
        f"Part des erreurs avec plus de 90 % de confiance : {_pct(summary['share_wrong_with_confidence_over_90'])}.",
        "",
        "## Par classe",
        "",
        "| Classe | Images PlantDoc | Rappel terrain | Rappel PlantVillage |",
        "|---|---|---|---|",
    ]
    rows = []
    for name, n in counts.items():
        recall = report.get(name, {}).get("recall")
        pv_recall = plantvillage["per_class"].get(name, {}).get("recall") if plantvillage else None
        rows.append((recall if recall is not None else -1, name, n, recall, pv_recall))
    for _, name, n, recall, pv_recall in sorted(rows):
        lines.append(f"| {name} | {n} | {_pct(recall)} | {_pct(pv_recall)} |")
    lines += [
        "",
        "Classes sans image dans PlantDoc, donc non évaluées : "
        + (", ".join(missing) if missing else "aucune")
        + ".",
        "",
        "## Confusions les plus fréquentes (vraie classe -> prédiction)",
        "",
    ]
    lines += [f"- {t} -> {p} : {c}" for t, p, c in confusions] or ["- aucune"]
    lines += [
        "",
        "## Figures",
        "",
        "![Matrice de confusion](confusion_matrix.png)",
        "![Grad-CAM des erreurs](gradcam_errors.png)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tta", action="store_true", help="test-time augmentation")
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    data_cfg, field_cfg = cfg["data"], cfg["field_eval"]
    class_names = list(data_cfg["classes"])
    model_path = args.model or Path(cfg["artifacts"]["models_dir"]) / "best.keras"
    data_dir = args.data_dir or Path(field_cfg["data_dir"])
    out_dir = args.out or Path(field_cfg["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = field_cfg["mapping"]
    df = build_field_dataframe(data_dir, mapping, class_names)
    if df.empty:
        raise SystemExit(f"No mapped images found under {data_dir}")
    missing = unmapped_classes(mapping, class_names)
    present = sorted(df["label_id"].unique().tolist())
    missing += [class_names[i] for i in range(len(class_names))
                if i not in present and class_names[i] not in missing]
    counts = df["label_name"].value_counts()
    print(f"{len(df)} field images, {len(present)} classes. Not covered: {missing}")

    model = keras.models.load_model(model_path)
    probs = predict_probs(model, df, data_cfg["img_size"], data_cfg["batch_size"], args.tta)
    y_true = df["label_id"].to_numpy()
    y_pred = probs.argmax(axis=1)

    present_names = [class_names[i] for i in present]
    report_kwargs = dict(labels=present, target_names=present_names, zero_division=0)
    report = classification_report(y_true, y_pred, output_dict=True, **report_kwargs)
    report_text = classification_report(y_true, y_pred, digits=4, **report_kwargs)
    summary = summarize(y_true, probs, class_names, present)
    summary.update({"tta": args.tta, "classes_not_covered": missing})

    (out_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({**summary, "per_class": report}, indent=2), encoding="utf-8"
    )

    cm_full = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plot_rect_confusion(cm_full[present], present_names, class_names,
                        out_dir / "confusion_matrix.png")
    confusions = top_confusions(cm_full, class_names, k=8)

    results = df.assign(
        pred_name=[class_names[i] for i in y_pred],
        confidence=probs.max(axis=1),
        correct=y_true == y_pred,
    )
    results.to_csv(out_dir / "predictions.csv", index=False)
    wrong = results[~results["correct"]]
    if not args.no_gradcam:
        plot_gradcam_errors(model, wrong, class_names, data_cfg["img_size"],
                            out_dir / "gradcam_errors.png")

    plantvillage = (
        json.loads(PLANTVILLAGE_METRICS.read_text(encoding="utf-8"))
        if PLANTVILLAGE_METRICS.exists()
        else None
    )
    write_report_fr(out_dir / "RESULTS.md", summary, report, counts, missing,
                    confusions, plantvillage, args.tta)

    print(report_text)
    print(json.dumps(summary, indent=2))
    print("\nTop confusions (true -> predicted, count):")
    for true_name, pred_name, count in confusions:
        print(f"  {true_name} -> {pred_name}: {count}")
    print(f"\nReport: {out_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
