"""Dataset ingestion, upright orientation correction, and PyTorch DataLoaders for EMNIST Balanced."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.preprocessing import fix_emnist_orientation

DATASET_NAME = "EMNIST Balanced (Extended MNIST)"
DATASET_SOURCE_URL = "https://www.nist.gov/itl/products-and-services/emnist-dataset"
DATASET_PAPER_CITATION = (
    "Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). "
    "EMNIST: Extending MNIST to handwritten letters. IJCNN 2017."
)

EMNIST_BALANCED_CLASSES: list[str] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t",
]


def get_project_root() -> Path:
    """Return the root directory of the CodeAlpha_HandwrittenCharacterRecognition repo."""
    return Path(__file__).resolve().parent.parent


class EMNISTUprightDataset(Dataset):
    """PyTorch Dataset wrapping EMNIST arrays with upright orientation and optional augmentation."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels.astype(np.int64)
        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.RandomAffine(
                        degrees=10,
                        translate=(0.08, 0.08),
                        scale=(0.90, 1.10),
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_u8 = self.images[idx]
        tensor = self.transform(img_u8)
        return tensor, int(self.labels[idx])


def load_emnist_balanced(
    raw_dir: Path | str | None = None,
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load EMNIST Balanced train/test arrays fixed to upright reading orientation."""
    root = Path(raw_dir) if raw_dir is not None else get_project_root() / "data" / "raw"
    root.mkdir(parents=True, exist_ok=True)

    train_ds = datasets.EMNIST(
        root=str(root), split="balanced", train=True, download=download
    )
    test_ds = datasets.EMNIST(
        root=str(root), split="balanced", train=False, download=download
    )

    X_train_full = fix_emnist_orientation(train_ds.data.numpy())
    y_train_full = train_ds.targets.numpy().astype(np.int64)
    X_test = fix_emnist_orientation(test_ds.data.numpy())
    y_test = test_ds.targets.numpy().astype(np.int64)

    classes = list(getattr(train_ds, "classes", EMNIST_BALANCED_CLASSES))
    return X_train_full, y_train_full, X_test, y_test, classes


def inspect_emnist_arrays(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Return summary diagnostics on array shapes, pixel ranges, and class balance."""
    train_counts = np.bincount(y_train_full, minlength=len(classes))
    test_counts = np.bincount(y_test, minlength=len(classes))
    return {
        "dataset_name": DATASET_NAME,
        "num_classes": len(classes),
        "classes": classes,
        "train_full_samples": int(len(X_train_full)),
        "test_samples": int(len(X_test)),
        "image_shape": list(X_train_full.shape[1:]),
        "dtype": str(X_train_full.dtype),
        "pixel_min": int(X_train_full.min()),
        "pixel_max": int(X_train_full.max()),
        "train_samples_per_class_min": int(train_counts.min()),
        "train_samples_per_class_max": int(train_counts.max()),
        "test_samples_per_class_min": int(test_counts.min()),
        "test_samples_per_class_max": int(test_counts.max()),
    }


def create_dataloaders(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_size: float = 0.1,
    batch_size: int = 256,
    random_state: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int]]:
    """Create stratified train, validation, and test DataLoaders."""
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    train_ds = EMNISTUprightDataset(X_train, y_train, augment=True)
    val_ds = EMNISTUprightDataset(X_val, y_val, augment=False)
    test_ds = EMNISTUprightDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    split_sizes = {
        "train": len(train_ds),
        "val": len(val_ds),
        "test": len(test_ds),
    }
    return train_loader, val_loader, test_loader, split_sizes


def save_processed_metadata_and_samples(
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
    summary: dict[str, Any],
    processed_dir: Path | str | None = None,
) -> Path:
    """Save label mapping metadata and authentic EMNIST test single & word samples."""
    out_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else get_project_root() / "data" / "processed"
    )
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "dataset_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save representative single character samples (digits, uppercase, lowercase)
    sample_chars = ["3", "7", "A", "E", "G", "R", "b", "d", "q"]
    class_to_idx = {ch: i for i, ch in enumerate(classes)}
    rng = np.random.default_rng(42)

    for ch in sample_chars:
        if ch not in class_to_idx:
            continue
        idx_candidates = np.where(y_test == class_to_idx[ch])[0]
        if len(idx_candidates) == 0:
            continue
        chosen = int(rng.choice(idx_candidates))
        # Invert to dark ink on white paper for realistic user-facing sample images
        inverted = 255 - X_test[chosen]
        safe_name = f"char_{'upper_' + ch if ch.isupper() else 'lower_' + ch if ch.islower() else ch}.png"
        Image.fromarray(inverted).save(samples_dir / safe_name)

    # Compose multi-character handwritten word/number samples from real EMNIST test glyphs
    word_examples = ["CODE", "AI26", "HELLO", "9482"]
    for word in word_examples:
        tiles: list[np.ndarray] = []
        for ch in word:
            if ch not in class_to_idx:
                continue
            idx_candidates = np.where(y_test == class_to_idx[ch])[0]
            chosen = int(rng.choice(idx_candidates))
            glyph = X_test[chosen]
            # Tightly crop horizontal whitespace so glyphs sit naturally next to each other
            cols = np.where(glyph.max(axis=0) > 25)[0]
            if len(cols) > 0:
                glyph = glyph[:, max(0, cols[0] - 2) : min(28, cols[-1] + 3)]
            tiles.append(glyph)
            tiles.append(np.zeros((28, 8), dtype=np.uint8))

        if tiles:
            canvas = np.concatenate(tiles[:-1], axis=1)
            padded = np.pad(canvas, ((10, 10), (12, 12)), mode="constant", constant_values=0)
            inverted_word = 255 - padded
            Image.fromarray(inverted_word).save(samples_dir / f"word_{word}.png")

    return meta_path
