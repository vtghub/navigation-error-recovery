"""CLI entry point for generating Drift-Sense synthetic image pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

from drift_sense.synthetic import generate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate labelled Drift-Sense image pairs.")
    parser.add_argument("--architecture", choices=("dram", "finfet", "both"), default="both")
    parser.add_argument("--num-pairs", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reference-size", type=int, default=1000)
    parser.add_argument("--search-size", type=int, default=1000)
    parser.add_argument("--profile", choices=("train", "heldout"), default="train")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = generate_dataset(
        args.output_dir, architecture=args.architecture, num_pairs=args.num_pairs, seed=args.seed,
        reference_size=args.reference_size, search_size=args.search_size,
        profile=args.profile,
    )
    print(f"Generated {len(samples)} pairs in {args.output_dir}")


if __name__ == "__main__":
    main()
