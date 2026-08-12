"""Train a compact Siamese CNN scorer from a prepared candidate manifest.

This script intentionally imports PyTorch only when invoked, preserving the
baseline repository on machines where the optional deep-learning runtime is not
installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
        return torch, nn, DataLoader, Dataset, WeightedRandomSampler
    except ModuleNotFoundError as error:
        raise SystemExit("PyTorch is required for this phase. Install requirements-cnn.txt in a GPU-enabled environment.") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Drift-Sense Siamese candidate scorer.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-weights", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--export-onnx", type=Path, default=None, help="optional ONNX output path")
    args = parser.parse_args()
    torch, nn, DataLoader, Dataset, WeightedRandomSampler = _require_torch()
    from PIL import Image
    import numpy as np
    from drift_sense.localization import _query_at_transform, load_grayscale
    from drift_sense.siamese import build_siamese

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]

    class CandidateDataset(Dataset):
        def __len__(self): return len(records)
        def __getitem__(self, index):
            record = records[index]
            reference, search = load_grayscale(record["reference"]), load_grayscale(record["search"])
            query = _query_at_transform(reference, record["scale"], record["rotation_deg"])
            x, y = round(record["center_x"] - record["width"] / 2), round(record["center_y"] - record["height"] / 2)
            patch = search[y:y + record["height"], x:x + record["width"]]
            def tensor(image):
                image = np.asarray(Image.fromarray(image.astype(np.uint8)).resize((args.image_size, args.image_size), Image.Resampling.BICUBIC), dtype=np.float32)
                return torch.from_numpy((image - image.mean()) / max(float(image.std()), 1e-6)).unsqueeze(0)
            return tensor(query), tensor(patch), torch.tensor(record["label"], dtype=torch.float32), torch.tensor([record["offset_x"], record["offset_y"]], dtype=torch.float32)

    labels = np.asarray([record["label"] for record in records], dtype=np.int64)
    class_count = np.bincount(labels, minlength=2)
    sample_weights = torch.as_tensor([1.0 / class_count[label] for label in labels], dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(records), replacement=True)
    loader = DataLoader(CandidateDataset(), batch_size=args.batch_size, sampler=sampler, num_workers=0)
    model = build_siamese().to(device)
    classifier_loss, offset_loss = nn.BCEWithLogitsLoss(), nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for reference, patch, label, offset in loader:
            reference, patch, label, offset = reference.to(device), patch.to(device), label.to(device), offset.to(device)
            logits, predicted_offset = model(reference, patch)
            mask = label > 0.5
            loss = classifier_loss(logits, label)
            if mask.any(): loss = loss + 0.25 * offset_loss(predicted_offset[mask], offset[mask])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += float(loss.detach())
        print(f"epoch={epoch + 1} loss={total / max(len(loader), 1):.4f}")
    args.output_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.cpu().state_dict(), "image_size": args.image_size, "architecture": "siamese_cnn_v1"}, args.output_weights)
    print(f"Saved Siamese CNN weights to {args.output_weights}")
    if args.export_onnx:
        args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
        model.eval()
        example = torch.zeros((1, 1, args.image_size, args.image_size))
        torch.onnx.export(
            model, (example, example), args.export_onnx, input_names=("reference", "candidate"),
            output_names=("match_logit", "offset_xy"), dynamic_axes={"reference": {0: "batch"}, "candidate": {0: "batch"}, "match_logit": {0: "batch"}, "offset_xy": {0: "batch"}}, opset_version=17,
        )
        print(f"Exported ONNX model to {args.export_onnx}")


if __name__ == "__main__":
    main()
