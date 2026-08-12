"""Measure whether coarse retrieval contains the labelled wafer site.

This separates candidate coverage from the reranker's ability to choose among
periodic alternatives. It is intentionally an offline diagnostic and never
changes evaluator-facing coordinate output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drift_sense.localization import ROTATION_AWARE_CANDIDATES, load_grayscale, retrieve_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Report coarse-candidate coverage on labelled data.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--per-scale", type=int, default=12)
    parser.add_argument("--rotation-aware", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    rotations = ROTATION_AWARE_CANDIDATES if args.rotation_aware else (0.0,)
    samples = []
    for sample in metadata["samples"]:
        reference = load_grayscale(str(args.dataset_dir / sample["reference_file"]))
        search = load_grayscale(str(args.dataset_dir / sample["search_file"]))
        candidates = retrieve_candidates(reference, search, per_scale=args.per_scale, rotation_candidates=rotations)
        nearest = min(
            ((candidate.center_x - sample["true_center_x"]) ** 2 + (candidate.center_y - sample["true_center_y"]) ** 2) ** 0.5
            for candidate in candidates
        )
        samples.append({"sample_id": sample["sample_id"], "nearest_candidate_error_px": nearest})
    nearest_errors = [sample["nearest_candidate_error_px"] for sample in samples]
    report = {
        "dataset_dir": str(args.dataset_dir),
        "pairs": len(samples),
        "per_scale": args.per_scale,
        "rotation_aware": args.rotation_aware,
        "rotation_candidates": list(rotations),
        "recall_within_10px": sum(error <= 10.0 for error in nearest_errors) / len(nearest_errors),
        "recall_within_20px": sum(error <= 20.0 for error in nearest_errors) / len(nearest_errors),
        "mean_nearest_candidate_error_px": sum(nearest_errors) / len(nearest_errors),
        "samples": samples,
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
