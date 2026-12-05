"""Deep learning architectures for Handwritten Character and Sequence Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class HandwrittenCharCNN(nn.Module):
    """Convolutional Neural Network for 28x28 handwritten character classification."""

    def __init__(self, num_classes: int = 47, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            # Block 1: 28x28 -> 14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15),
            # Block 2: 14x14 -> 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.20),
            # Block 3: 7x7 -> 1x1 global feature vector
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for an input batch of shape (B, 1, 28, 28)."""
        x = self.features(x)
        return self.classifier(x)


class HandwrittenCRNN(nn.Module):
    """CRNN (CNN + Bidirectional GRU + CTC) architecture for full word/line recognition.

    Provided as the sequence-modeling extension for end-to-end word/sentence recognition
    without explicit character segmentation. Output shape: (seq_len, batch, num_classes + 1).
    """

    def __init__(self, num_classes: int = 47, hidden_size: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        # Reduce height (32 -> 1) while preserving horizontal sequence steps
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.2,
        )
        # +1 for CTC blank token at index 0
        self.head = nn.Linear(hidden_size * 2, num_classes + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log-probabilities over sequence frames for CTC decoding."""
        conv = self.cnn(x)  # (B, 128, 1, W')
        conv = conv.squeeze(2).permute(2, 0, 1)  # (W', B, 128)
        seq_out, _ = self.rnn(conv)
        logits = self.head(seq_out)  # (W', B, num_classes + 1)
        return torch.log_softmax(logits, dim=-1)
