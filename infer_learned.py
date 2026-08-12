"""Run a trained Drift-Sense ambiguity-aware re-ranker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drift_sense.localization import load_grayscale
from drift_sense.reranker import load_reranker, rerank_reference


def main() -> None:
    parser = argparse.ArgumentParser(description="Output a learned reference localization coordinate.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    candidate, confidence, ambiguity_count = rerank_reference(
        load_grayscale(str(args.reference)), load_grayscale(str(args.search)), load_reranker(args.weights),
    )
    if args.json:
        print(json.dumps({"center_x": candidate.center_x, "center_y": candidate.center_y, "confidence": confidence, "ambiguous_candidates": ambiguity_count}, indent=2))
    else:
        print(f"({candidate.center_x:.2f}, {candidate.center_y:.2f})")


if __name__ == "__main__":
    main()
