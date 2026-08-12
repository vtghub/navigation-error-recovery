"""Run Siamese candidate scoring and local coordinate refinement on one pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from drift_sense.localization import _query_at_transform, load_grayscale, retrieve_candidates
from drift_sense.siamese import build_siamese, require_torch


def _tensor(image: np.ndarray, image_size: int, torch):
    resized = np.asarray(
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).resize((image_size, image_size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    normalized = (resized - resized.mean()) / max(float(resized.std()), 1e-6)
    return torch.from_numpy(normalized).unsqueeze(0)


def locate_siamese(reference: np.ndarray, search: np.ndarray, weights: Path, *, device: str = "cpu", per_scale: int = 12):
    torch, _ = require_torch()
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model = build_siamese().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image_size = int(checkpoint["image_size"])
    candidates = retrieve_candidates(reference, search, per_scale=per_scale)
    references, patches, valid = [], [], []
    for candidate in candidates:
        x, y = round(candidate.center_x - candidate.width / 2), round(candidate.center_y - candidate.height / 2)
        patch = search[y:y + candidate.height, x:x + candidate.width]
        if patch.shape != (candidate.height, candidate.width):
            continue
        references.append(_tensor(_query_at_transform(reference, candidate.scale, candidate.rotation_deg), image_size, torch))
        patches.append(_tensor(patch, image_size, torch))
        valid.append(candidate)
    with torch.no_grad():
        logits, offsets = model(torch.stack(references).to(device), torch.stack(patches).to(device))
        probabilities, offsets = torch.sigmoid(logits).cpu().numpy(), offsets.cpu().numpy()
    best = float(probabilities.max())
    near = np.flatnonzero(probabilities >= best - 0.01)
    center_x, center_y = search.shape[1] / 2, search.shape[0] / 2
    index = min(near, key=lambda item: ((valid[item].center_x - center_x) ** 2 + (valid[item].center_y - center_y) ** 2, -probabilities[item]))
    candidate = valid[int(index)]
    offset = np.clip(offsets[int(index)], -0.5, 0.5)
    x = candidate.center_x + float(offset[0] * candidate.width)
    y = candidate.center_y + float(offset[1] * candidate.height)
    ordered = np.partition(probabilities, -2)
    confidence = float(1 - np.exp(-10 * max(best - float(ordered[-2]), 0))) if len(probabilities) > 1 else 1.0
    return {"center_x": x, "center_y": y, "score": confidence, "raw_score": best, "candidates": len(valid)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Localize a reference with trained Siamese CNN weights.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = locate_siamese(load_grayscale(str(args.reference)), load_grayscale(str(args.search)), args.weights, device=args.device)
    print(json.dumps(result, indent=2) if args.json else f"({result['center_x']:.2f}, {result['center_y']:.2f})")


if __name__ == "__main__":
    main()
