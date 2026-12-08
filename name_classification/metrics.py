"""Metrics and plots for the shared test set."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def scores(targets, predictions, labels=None) -> dict:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", labels=labels, zero_division=0)),
    }


def describe_predictions(names, targets, predictions, labels) -> dict:
    normal_lengths = np.array([len(name) for name in names])
    groups = {
        "1–4": normal_lengths <= 4,
        "5–7": (normal_lengths >= 5) & (normal_lengths <= 7),
        "8+": normal_lengths >= 8,
    }
    labels_per_name = {}
    for name, target in zip(names, targets):
        labels_per_name.setdefault(name, set()).add(int(target))
    ambiguous = np.array([len(labels_per_name[name]) > 1 for name in names], dtype=bool)
    matrix = confusion_matrix(targets, predictions, labels=range(len(labels)))
    errors = [(labels[i], labels[j], int(matrix[i, j])) for i in range(len(labels))
              for j in range(len(labels)) if i != j and matrix[i, j]]
    recalls = np.diag(matrix) / matrix.sum(axis=1)
    return {
        **scores(targets, predictions, labels=list(range(len(labels)))),
        "by_length": {
            key: {"rows": int(mask.sum()), "accuracy": float(accuracy_score(targets[mask], predictions[mask])) if mask.any() else None}
            for key, mask in groups.items()
        },
        "by_ambiguity": {
            key: {
                "rows": int(mask.sum()),
                "unique_spellings": len({name for name, keep in zip(names, mask) if keep}),
                "accuracy": float(accuracy_score(targets[mask], predictions[mask])) if mask.any() else None,
            }
            for key, mask in (("same_spelling_multiple_labels", ambiguous), ("one_label", ~ambiguous))
        },
        "top_confusions": [
            {"actual": actual, "predicted": predicted, "count": count}
            for actual, predicted, count in sorted(errors, key=lambda item: -item[2])[:8]
        ],
        "recall_by_label": dict(zip(labels, recalls.tolist())),
        "confusion": matrix.tolist(),
    }


def save_plots(output: Path, labels, models, curves) -> None:
    figure, axes = plt.subplots(1, len(models), figsize=(15, 5.1), layout="constrained")
    for axis, (title, info) in zip(axes, models.items()):
        matrix = np.asarray(info["test"]["confusion"], dtype=float)
        image = axis.imshow(matrix / matrix.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        axis.set_title(title.upper())
        axis.set_xticks(range(len(labels)), labels, rotation=70, ha="right", fontsize=7)
        axis.set_yticks(range(len(labels)), labels, fontsize=7)
        axis.set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    figure.colorbar(image, ax=axes, shrink=0.73, label="Fraction within true label")
    figure.savefig(output / "confusion.png", dpi=190)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.3, 4.4), layout="constrained")
    seed_order = list(dict.fromkeys(seed for _, seed in curves))
    for (kind, seed), history in curves.items():
        color = {"rnn": "#1e5a89", "gru": "#9b451e"}[kind]
        axis.plot([row["epoch"] for row in history], [row["validation_macro_f1"] for row in history],
                  alpha=0.78, color=color, linestyle=("-", "--", ":")[seed_order.index(seed) % 3], label=f"{kind.upper()} · {seed}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation Macro-F1")
    axis.grid(alpha=0.22)
    axis.legend(ncol=2)
    figure.savefig(output / "learning-curves.png", dpi=185)
    plt.close(figure)

    with (output / "learning-curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=["model", "seed", "epoch", "training_loss", "validation_accuracy", "validation_macro_f1"])
        writer.writeheader()
        for (kind, seed), history in curves.items():
            writer.writerows({"model": kind, "seed": seed, **row} for row in history)
