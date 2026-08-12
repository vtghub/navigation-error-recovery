"""Train the portable ambiguity-aware re-ranker on generated metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from drift_sense.localization import ROTATION_AWARE_CANDIDATES, LocalizationCandidate, load_grayscale, retrieve_candidates
from drift_sense.reranker import candidate_features, fit_mlp_reranker, fit_reranker


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Drift-Sense periodic-candidate re-ranker.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-weights", type=Path, required=True)
    parser.add_argument("--tolerance-px", type=float, default=10.0)
    parser.add_argument("--per-scale", type=int, default=12)
    parser.add_argument("--model", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--rotation-aware", action="store_true", help="mine candidates with the five-angle robustness preset")
    args = parser.parse_args()
    payload = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    all_features: list[np.ndarray] = []
    labels: list[int] = []
    rotations = ROTATION_AWARE_CANDIDATES if args.rotation_aware else (0.0,)
    for sample in payload["samples"]:
        reference = load_grayscale(str(args.dataset_dir / sample["reference_file"]))
        search = load_grayscale(str(args.dataset_dir / sample["search_file"]))
        candidates = retrieve_candidates(reference, search, per_scale=args.per_scale, rotation_candidates=rotations)
        # Always add the labelled site during training; it guarantees a positive
        # example even when raw correlation loses it among periodic decoys.
        labelled_scale = sample["pattern_width"] / reference.shape[1]
        candidates.append(LocalizationCandidate(
            sample["true_center_x"], sample["true_center_y"], 0.0, labelled_scale,
            int(sample["pattern_width"]), int(sample["pattern_height"]), 0.0,
        ))
        query_cache = {}
        for candidate in candidates:
            all_features.append(candidate_features(reference, search, candidate, query_cache=query_cache))
            distance = ((candidate.center_x - sample["true_center_x"]) ** 2 + (candidate.center_y - sample["true_center_y"]) ** 2) ** 0.5
            labels.append(int(distance <= args.tolerance_px))
    feature_matrix, label_array = np.vstack(all_features), np.asarray(labels, dtype=np.float64)
    model = fit_mlp_reranker(feature_matrix, label_array) if args.model == "mlp" else fit_reranker(feature_matrix, label_array)
    model.save(args.output_weights)
    print(f"Trained {args.model} model on {len(labels)} candidates ({sum(labels)} positive); wrote {args.output_weights}")


if __name__ == "__main__":
    main()
