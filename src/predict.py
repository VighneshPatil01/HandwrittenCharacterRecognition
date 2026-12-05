"""Inference utilities for single-character and multi-character word recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.dataset import EMNIST_BALANCED_CLASSES, get_project_root
from src.model import HandwrittenCharCNN
from src.preprocessing import (
    ImageInput,
    preprocess_single_character,
    segment_characters_from_word,
)


def get_default_model_path() -> Path:
    """Return the default path to the trained HandwrittenCharCNN checkpoint."""
    return get_project_root() / "models" / "char_cnn.pt"


def load_char_model(
    model_path: Path | str | None = None,
) -> tuple[HandwrittenCharCNN, list[str], torch.device]:
    """Load the serialized PyTorch CNN checkpoint and return (model, classes, device)."""
    path = Path(model_path) if model_path is not None else get_default_model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at '{path}'. Run 'python -m src.train' first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classes = list(checkpoint.get("classes", EMNIST_BALANCED_CLASSES))
    num_classes = int(checkpoint.get("num_classes", len(classes)))

    model = HandwrittenCharCNN(num_classes=num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, classes, device


def _tile_to_tensor(tile_01: np.ndarray, device: torch.device) -> torch.Tensor:
    """Normalize a [0, 1] 28x28 tile into a (1, 1, 28, 28) tensor matching training."""
    normed = (tile_01.astype(np.float32) - 0.5) / 0.5
    return torch.from_numpy(normed).unsqueeze(0).unsqueeze(0).to(device)


@torch.no_grad()
def predict_character(
    image_source: ImageInput,
    model: HandwrittenCharCNN | None = None,
    classes: list[str] | None = None,
    device: torch.device | None = None,
    model_path: Path | str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict a single handwritten character and return top-K probability breakdown."""
    if model is None or classes is None or device is None:
        model, classes, device = load_char_model(model_path)

    tile = preprocess_single_character(image_source)
    tensor = _tile_to_tensor(tile, device)

    logits = model(tensor)
    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    k = min(max(1, top_k), len(classes))
    top_indices = np.argsort(probs)[::-1][:k]

    top_predictions = [
        {"character": classes[int(i)], "probability": round(float(probs[int(i)]), 4)}
        for i in top_indices
    ]

    return {
        "predicted_char": top_predictions[0]["character"],
        "confidence": top_predictions[0]["probability"],
        "top_k_predictions": top_predictions,
        "preprocessed_tile": (tile * 255.0).clip(0, 255).astype(np.uint8),
    }


@torch.no_grad()
def predict_word(
    image_source: ImageInput,
    model: HandwrittenCharCNN | None = None,
    classes: list[str] | None = None,
    device: torch.device | None = None,
    model_path: Path | str | None = None,
    space_gap_ratio: float = 0.75,
) -> dict[str, Any]:
    """Segment a multi-character word/number image and decode the sequence using the CNN."""
    if model is None or classes is None or device is None:
        model, classes, device = load_char_model(model_path)

    segments = segment_characters_from_word(image_source)
    tiles = [tile for _, tile in segments]
    boxes = [box for box, _ in segments]

    batch = torch.cat([_tile_to_tensor(t, device) for t in tiles], dim=0)
    logits = model(batch)
    probs_batch = torch.softmax(logits, dim=-1).cpu().numpy()

    widths = [max(1, box[2] - box[0]) for box in boxes]
    median_width = float(np.median(widths)) if widths else 10.0

    recognized_chars: list[str] = []
    character_details: list[dict[str, Any]] = []

    for idx, ((x0, y0, x1, y1), tile, probs) in enumerate(zip(boxes, tiles, probs_batch)):
        if idx > 0:
            prev_x1 = boxes[idx - 1][2]
            gap = x0 - prev_x1
            if gap > space_gap_ratio * median_width:
                recognized_chars.append(" ")

        top3_idx = np.argsort(probs)[::-1][:3]
        best_char = classes[int(top3_idx[0])]
        best_conf = round(float(probs[int(top3_idx[0])]), 4)
        recognized_chars.append(best_char)

        character_details.append(
            {
                "index": idx + 1,
                "character": best_char,
                "confidence": best_conf,
                "bbox": [x0, y0, x1, y1],
                "top_3": [
                    {"character": classes[int(i)], "probability": round(float(probs[int(i)]), 4)}
                    for i in top3_idx
                ],
                "tile": (tile * 255.0).clip(0, 255).astype(np.uint8),
            }
        )

    mean_conf = (
        round(float(np.mean([c["confidence"] for c in character_details])), 4)
        if character_details
        else 0.0
    )

    return {
        "recognized_text": "".join(recognized_chars),
        "character_count": len(character_details),
        "mean_confidence": mean_conf,
        "characters": character_details,
    }
