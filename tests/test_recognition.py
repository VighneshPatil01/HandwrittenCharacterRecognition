"""Pytest suite for dataset orientation, image preprocessing, CNN/CRNN models, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.dataset import EMNIST_BALANCED_CLASSES, load_emnist_balanced
from src.model import HandwrittenCRNN, HandwrittenCharCNN
from src.predict import load_char_model, predict_character, predict_word
from src.preprocessing import (
    fix_emnist_orientation,
    preprocess_single_character,
    segment_characters_from_word,
)
from src.train import train_and_evaluate


def test_fix_emnist_orientation_shape_and_transpose() -> None:
    """Verify EMNIST orientation fix transposes 2D and 3D arrays cleanly."""
    sample = np.arange(28 * 28, dtype=np.uint8).reshape(28, 28)
    fixed = fix_emnist_orientation(sample)
    assert fixed.shape == (28, 28)
    assert np.array_equal(fixed, sample.T)

    batch = np.stack([sample, sample], axis=0)
    fixed_batch = fix_emnist_orientation(batch)
    assert fixed_batch.shape == (2, 28, 28)
    assert np.array_equal(fixed_batch[0], sample.T)


def test_preprocess_single_character_handles_black_on_white() -> None:
    """Verify dark ink on white canvas is inverted, centered, and normalized to (28, 28)."""
    img = Image.new("L", (100, 100), color=255)
    draw = ImageDraw.Draw(img)
    draw.line([(50, 20), (50, 80)], fill=0, width=8)

    tile = preprocess_single_character(img)
    assert tile.shape == (28, 28)
    assert tile.dtype == np.float32
    assert 0.0 <= tile.min() <= tile.max() <= 1.0
    # Corners must be dark background while center has white ink
    assert tile[0, 0] == 0.0
    assert tile[14, 14] > 0.5


def test_blank_image_raises_value_error() -> None:
    """Verify empty/blank images raise a clear ValueError instead of silent garbage."""
    blank = Image.new("L", (64, 64), color=255)
    with pytest.raises(ValueError, match="No handwritten"):
        preprocess_single_character(blank)


def test_word_segmentation_extracts_ordered_glyphs() -> None:
    """Verify connected-component segmentation extracts multiple glyphs left-to-right."""
    img = Image.new("L", (160, 60), color=255)
    draw = ImageDraw.Draw(img)
    # Draw three distinct separated glyphs left to right
    draw.rectangle([15, 15, 30, 45], fill=0)
    draw.ellipse([65, 15, 90, 45], outline=0, width=5)
    draw.line([(120, 15), (140, 45)], fill=0, width=5)

    segments = segment_characters_from_word(img)
    assert len(segments) == 3
    xs = [box[0] for box, _ in segments]
    assert xs == sorted(xs)
    for _, tile in segments:
        assert tile.shape == (28, 28)


def test_cnn_and_crnn_forward_shapes() -> None:
    """Verify both HandwrittenCharCNN and HandwrittenCRNN produce expected tensor shapes."""
    cnn = HandwrittenCharCNN(num_classes=47)
    x_char = torch.randn(4, 1, 28, 28)
    out_char = cnn(x_char)
    assert out_char.shape == (4, 47)

    crnn = HandwrittenCRNN(num_classes=47)
    x_word = torch.randn(2, 1, 32, 128)
    out_seq = crnn(x_word)
    assert out_seq.ndim == 3
    assert out_seq.shape[1] == 2
    assert out_seq.shape[2] == 48  # 47 classes + 1 CTC blank


def test_emnist_balanced_loads_expected_classes() -> None:
    """Verify EMNIST Balanced raw data loads with 47 classes and expected dimensions."""
    X_tr, y_tr, X_te, y_te, classes = load_emnist_balanced(download=False)
    assert len(classes) == 47
    assert classes == EMNIST_BALANCED_CLASSES
    assert X_tr.shape == (112800, 28, 28)
    assert X_te.shape == (18800, 28, 28)
    assert len(y_tr) == 112800
    assert len(y_te) == 18800


def test_training_smoke_and_inference(tmp_path: Path) -> None:
    """Run a fast 1-epoch limited-batch training smoke test and verify single & word prediction."""
    model_file = tmp_path / "char_cnn.pt"
    reports_dir = tmp_path / "reports"
    processed_dir = tmp_path / "processed"

    report = train_and_evaluate(
        epochs=1,
        batch_size=128,
        processed_dir=processed_dir,
        model_output_path=model_file,
        reports_dir=reports_dir,
        max_batches_per_epoch=5,
    )

    assert model_file.exists()
    assert (reports_dir / "model_metrics.json").exists()
    assert (reports_dir / "figures" / "training_curves.png").exists()
    assert (reports_dir / "figures" / "confusion_matrix.png").exists()
    assert "accuracy" in report["test_metrics"]

    model, classes, device = load_char_model(model_file)
    sample_path = processed_dir / "samples" / "char_7.png"
    assert sample_path.exists()

    char_pred = predict_character(sample_path, model=model, classes=classes, device=device, top_k=5)
    assert char_pred["predicted_char"] in classes
    assert 0.0 <= char_pred["confidence"] <= 1.0
    assert len(char_pred["top_k_predictions"]) == 5

    word_path = processed_dir / "samples" / "word_CODE.png"
    assert word_path.exists()
    word_pred = predict_word(word_path, model=model, classes=classes, device=device)
    assert isinstance(word_pred["recognized_text"], str)
    assert word_pred["character_count"] >= 1


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    """Verify loading a nonexistent checkpoint path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_char_model(tmp_path / "missing.pt")
