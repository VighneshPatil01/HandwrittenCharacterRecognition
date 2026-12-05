"""Training pipeline for the Handwritten Character Recognition CNN."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.dataset import (
    create_dataloaders,
    get_project_root,
    inspect_emnist_arrays,
    load_emnist_balanced,
    save_processed_metadata_and_samples,
)
from src.evaluate import evaluate_and_save_reports
from src.model import HandwrittenCharCNN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (mean_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for batch_idx, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def train_and_evaluate(
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1.5e-3,
    raw_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
    model_output_path: Path | str | None = None,
    reports_dir: Path | str | None = None,
    max_batches_per_epoch: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train HandwrittenCharCNN on EMNIST Balanced, save best weights, and evaluate on test set."""
    set_reproducible_seed(random_state)
    root = get_project_root()

    model_path = (
        Path(model_output_path)
        if model_output_path is not None
        else root / "models" / "char_cnn.pt"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s", device)

    logger.info("Loading EMNIST Balanced dataset...")
    X_train_full, y_train_full, X_test, y_test, classes = load_emnist_balanced(
        raw_dir=raw_dir, download=True
    )
    dataset_summary = inspect_emnist_arrays(
        X_train_full, y_train_full, X_test, y_test, classes
    )

    save_processed_metadata_and_samples(
        X_test, y_test, classes, dataset_summary, processed_dir=processed_dir
    )

    train_loader, val_loader, test_loader, split_sizes = create_dataloaders(
        X_train_full,
        y_train_full,
        X_test,
        y_test,
        val_size=0.1,
        batch_size=batch_size,
        random_state=random_state,
    )
    dataset_summary["split_sizes"] = split_sizes
    logger.info("Split sizes: %s", split_sizes)

    model = HandwrittenCharCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )

    best_val_acc = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=max_batches_per_epoch,
        )
        val_loss, val_acc = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=max_batches_per_epoch,
        )
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    checkpoint = {
        "architecture": "HandwrittenCharCNN",
        "num_classes": len(classes),
        "classes": classes,
        "image_size": 28,
        "normalization": {"mean": 0.5, "std": 0.5},
        "best_val_accuracy": round(best_val_acc, 4),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, model_path)
    logger.info("Saved best model checkpoint (val_acc=%.4f) to %s", best_val_acc, model_path)

    metadata_path = model_path.parent / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "architecture": checkpoint["architecture"],
                "num_classes": checkpoint["num_classes"],
                "classes": classes,
                "image_size": 28,
                "normalization": checkpoint["normalization"],
                "best_val_accuracy": checkpoint["best_val_accuracy"],
                "epochs_trained": epochs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = evaluate_and_save_reports(
        model=model,
        test_loader=test_loader,
        X_test=X_test,
        classes=classes,
        history=history,
        dataset_summary=dataset_summary,
        device=device,
        reports_dir=reports_dir,
    )
    return report


def main() -> None:
    """CLI entrypoint for training and evaluating HandwrittenCharCNN."""
    report = train_and_evaluate(epochs=10)
    m = report["test_metrics"]
    print("\nHeld-Out EMNIST Balanced Test Set Evaluation:")
    print(f"  - Accuracy:        {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    print(f"  - Top-3 Accuracy:  {m['top_3_accuracy']:.4f} ({m['top_3_accuracy']*100:.2f}%)")
    print(f"  - Top-5 Accuracy:  {m['top_5_accuracy']:.4f} ({m['top_5_accuracy']*100:.2f}%)")
    print(f"  - Macro Precision: {m['macro_precision']:.4f}")
    print(f"  - Macro Recall:    {m['macro_recall']:.4f}")
    print(f"  - Macro F1-Score:  {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
