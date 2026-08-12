"""Optional PyTorch Siamese scorer used after coarse candidate retrieval."""

from __future__ import annotations


def require_torch():
    try:
        import torch
        from torch import nn
        return torch, nn
    except ModuleNotFoundError as error:
        raise RuntimeError("Install requirements-cnn.txt to use the Siamese CNN.") from error


def build_siamese():
    torch, nn = require_torch()

    class SiameseScorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(nn.Linear(64 * 3, 96), nn.ReLU(), nn.Linear(96, 3))

        def forward(self, reference, patch):
            ref = self.encoder(reference).flatten(1)
            candidate = self.encoder(patch).flatten(1)
            output = self.head(torch.cat((ref, candidate, torch.abs(ref - candidate)), dim=1))
            return output[:, 0], output[:, 1:]

    return SiameseScorer()
