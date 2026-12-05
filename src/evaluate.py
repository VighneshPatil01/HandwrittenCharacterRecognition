"""Model evaluation, confusion matrix/curve plotting, and JSON reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import get_project_root


@torch.no_grad()
def collect_test_predictions(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over test_loader and return (y_true, y_pred, probabilities)."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)

        all_targets.append(targets.numpy())
        all_preds.append(preds)
        all_probs.append(probs)

    return (
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def _top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Compute top-k classification accuracy from predicted class probabilities."""
    top_k_preds = np.argsort(y_prob, axis=1)[:, -k:]
    matches = [y_true[i] in top_k_preds[i] for i in range(len(y_true))]
    return float(np.mean(matches))


def plot_training_curves(history: list[dict[str, float]], output_path: Path) -> Path:
    """Plot training and validation loss/accuracy curves across epochs."""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Validation Loss")
    ax1.set_title("Cross-Entropy Loss per Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in train_acc], marker="o", label="Train Accuracy")
    ax2.plot(epochs, [a * 100 for a in val_acc], marker="s", label="Validation Accuracy")
    ax2.set_title("Classification Accuracy per Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("HandwrittenCharCNN Training Progress", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
) -> Path:
    """Plot row-normalized confusion matrix heatmap across all character classes."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm_norm,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar_kws={"label": "Recall (Row-Normalized)"},
        ax=ax,
    )
    ax.set_title("Normalized Confusion Matrix — EMNIST Balanced Test Set (47 Classes)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("True Character")
    plt.xticks(rotation=0, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_per_class_accuracy(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
) -> tuple[Path, list[dict[str, Any]]]:
    """Plot per-class accuracy bar chart and return sorted per-class accuracy records."""
    per_class_acc = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    records = [
        {"character": classes[i], "accuracy": round(float(per_class_acc[i]), 4)}
        for i in range(len(classes))
    ]
    sorted_records = sorted(records, key=lambda r: r["accuracy"])

    fig, ax = plt.subplots(figsize=(14, 5.2))
    colors = ["#d9534f" if acc < 0.75 else "#2b6cb0" for acc in per_class_acc]
    ax.bar(classes, per_class_acc * 100, color=colors)
    ax.axhline(float(np.mean(per_class_acc)) * 100, color="darkgreen", linestyle="--", linewidth=1.4, label=f"Mean ({np.mean(per_class_acc)*100:.1f}%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-Class Test Accuracy Across 47 EMNIST Characters", fontsize=13, fontweight="bold")
    ax.set_xlabel("Character Class")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path, sorted_records


def plot_sample_predictions(
    X_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    output_path: Path,
    num_samples: int = 16,
) -> Path:
    """Plot a 4x4 grid of test samples annotated with true vs predicted character and confidence."""
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X_test), size=min(num_samples, len(X_test)), replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(9.5, 9.5))
    for ax, idx in zip(axes.ravel(), indices):
        true_lbl = classes[int(y_true[idx])]
        pred_lbl = classes[int(y_pred[idx])]
        conf = float(y_prob[idx, int(y_pred[idx])]) * 100
        correct = int(y_true[idx]) == int(y_pred[idx])

        ax.imshow(X_test[idx], cmap="gray")
        ax.set_title(
            f"True: '{true_lbl}' | Pred: '{pred_lbl}' ({conf:.0f}%)",
            fontsize=9.5,
            color="darkgreen" if correct else "crimson",
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle("Held-Out EMNIST Test Predictions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_and_save_reports(
    model: torch.nn.Module,
    test_loader: DataLoader,
    X_test: np.ndarray,
    classes: list[str],
    history: list[dict[str, float]],
    dataset_summary: dict[str, Any],
    device: torch.device,
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate trained CNN on held-out test set, generate figures, and write JSON report."""
    out_dir = Path(reports_dir) if reports_dir is not None else get_project_root() / "reports"
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, y_prob = collect_test_predictions(model, test_loader, device)

    test_acc = float(accuracy_score(y_true, y_pred))
    top3_acc = _top_k_accuracy(y_true, y_prob, k=min(3, len(classes)))
    top5_acc = _top_k_accuracy(y_true, y_prob, k=min(5, len(classes)))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    cls_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    curves_path = plot_training_curves(history, figures_dir / "training_curves.png")
    cm_path = plot_confusion_matrix(cm, classes, figures_dir / "confusion_matrix.png")
    per_class_path, per_class_sorted = plot_per_class_accuracy(
        cm, classes, figures_dir / "per_class_accuracy.png"
    )
    samples_path = plot_sample_predictions(
        X_test, y_true, y_pred, y_prob, classes, figures_dir / "sample_predictions.png"
    )

    def _to_report_path(path: Path) -> str:
        root = get_project_root()
        try:
            return str(path.relative_to(root)).replace("\\", "/")
        except ValueError:
            return str(path.relative_to(out_dir)).replace("\\", "/")

    report_payload: dict[str, Any] = {
        "model_architecture": "HandwrittenCharCNN (5-layer BatchNorm CNN + GlobalAvgPool)",
        "sequence_extension_available": "HandwrittenCRNN (CNN + Bidirectional GRU + CTC)",
        "dataset_summary": dataset_summary,
        "test_metrics": {
            "accuracy": round(test_acc, 4),
            "top_3_accuracy": round(top3_acc, 4),
            "top_5_accuracy": round(top5_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        },
        "lowest_accuracy_classes": per_class_sorted[:8],
        "highest_accuracy_classes": list(reversed(per_class_sorted[-8:])),
        "per_class_report": {
            ch: {
                "precision": round(float(cls_report[ch]["precision"]), 4),
                "recall": round(float(cls_report[ch]["recall"]), 4),
                "f1_score": round(float(cls_report[ch]["f1-score"]), 4),
                "support": int(cls_report[ch]["support"]),
            }
            for ch in classes
            if ch in cls_report
        },
        "training_history": history,
        "figures": {
            "training_curves": _to_report_path(curves_path),
            "confusion_matrix": _to_report_path(cm_path),
            "per_class_accuracy": _to_report_path(per_class_path),
            "sample_predictions": _to_report_path(samples_path),
        },
    }

    metrics_path = out_dir / "model_metrics.json"
    metrics_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return report_payload
