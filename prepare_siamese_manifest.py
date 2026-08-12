"""Build labelled hard-negative candidate records for Siamese CNN training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drift_sense.localization import LocalizationCandidate, load_grayscale, retrieve_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare hard-negative records for Siamese training.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scale", type=int, default=8)
    parser.add_argument("--tolerance-px", type=float, default=10.0)
    args = parser.parse_args()
    payload = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    records: list[dict] = []
    for sample in payload["samples"]:
        reference_path, search_path = args.dataset_dir / sample["reference_file"], args.dataset_dir / sample["search_file"]
        candidates = retrieve_candidates(load_grayscale(str(reference_path)), load_grayscale(str(search_path)), per_scale=args.per_scale)
        parameters = sample["parameters"]
        # Preserve a guaranteed positive example even if coarse retrieval misses it.
        candidates.append(LocalizationCandidate(
            sample["true_center_x"], sample["true_center_y"], 0.0,
            sample["pattern_width"] / payload["reference_size"], sample["pattern_width"], sample["pattern_height"],
            float(parameters.get("rotation_deg", 0.0)),
        ))
        for candidate in candidates:
            dx, dy = candidate.center_x - sample["true_center_x"], candidate.center_y - sample["true_center_y"]
            distance = (dx * dx + dy * dy) ** 0.5
            records.append({
                "reference": str(reference_path.resolve()), "search": str(search_path.resolve()),
                "center_x": candidate.center_x, "center_y": candidate.center_y,
                "width": candidate.width, "height": candidate.height,
                "scale": candidate.scale, "rotation_deg": candidate.rotation_deg,
                "label": int(distance <= args.tolerance_px),
                "offset_x": -dx / max(candidate.width, 1), "offset_y": -dy / max(candidate.height, 1),
                "sample_id": sample["sample_id"], "architecture": sample["architecture"],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    positive_count = sum(record["label"] for record in records)
    print(f"Wrote {len(records)} candidates ({positive_count} positives) to {args.output}")


if __name__ == "__main__":
    main()
