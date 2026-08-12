"""Validate the portable on-disk dataset contract before model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def validate(dataset_dir: Path) -> list[str]:
    payload = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    search_size = int(payload["search_size"])
    if payload.get("profile") not in {"train", "heldout"}:
        errors.append("dataset profile must be train or heldout")
    for sample in payload["samples"]:
        reference_path, search_path = dataset_dir / sample["reference_file"], dataset_dir / sample["search_file"]
        if not reference_path.is_file() or not search_path.is_file():
            errors.append(f"{sample['sample_id']}: missing image file")
            continue
        with Image.open(reference_path) as reference, Image.open(search_path) as search:
            if reference.mode != "L" or search.mode != "L":
                errors.append(f"{sample['sample_id']}: images must be grayscale")
            if search.size != (search_size, search_size):
                errors.append(f"{sample['sample_id']}: search dimensions differ from metadata")
        x, y = float(sample["true_center_x"]), float(sample["true_center_y"])
        if not (0 <= x < search_size and 0 <= y < search_size):
            errors.append(f"{sample['sample_id']}: target center is outside the search image")
        if sample["parameters"].get("profile") != payload.get("profile"):
            errors.append(f"{sample['sample_id']}: sample profile disagrees with dataset profile")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a generated Drift-Sense dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()
    errors = validate(args.dataset_dir)
    if errors:
        raise SystemExit("Dataset validation failed:\n- " + "\n- ".join(errors))
    print("Dataset validation passed")


if __name__ == "__main__":
    main()
