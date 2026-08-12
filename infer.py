"""Run the current Drift-Sense localization baseline on one image pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drift_sense.localization import load_grayscale, locate_reference
from drift_sense.reranker import load_reranker, rerank_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Output the reference center in the search image.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None, help="optional trained re-ranker JSON")
    parser.add_argument("--json", action="store_true", help="include baseline diagnostics in JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference, search = load_grayscale(str(args.reference)), load_grayscale(str(args.search))
    if args.weights:
        candidate, confidence, ambiguity_count = rerank_reference(reference, search, load_reranker(args.weights))
        result = {"center_x": candidate.center_x, "center_y": candidate.center_y, "score": confidence,
                  "scale": candidate.scale, "ambiguous_candidates": ambiguity_count, "model": "learned_reranker"}
    else:
        baseline = locate_reference(reference, search)
        result = {**baseline.__dict__, "model": "classical_baseline"}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        # This is intentionally the only standard output required by evaluators.
        print(f"({result['center_x']:.2f}, {result['center_y']:.2f})")


if __name__ == "__main__":
    main()
