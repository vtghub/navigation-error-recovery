"""Benchmark the baseline against labelled generated data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from drift_sense.localization import load_grayscale, locate_reference
from drift_sense.reranker import load_reranker, rerank_reference


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark localization on generated Drift-Sense pairs.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tolerance-px", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None, help="optional trained re-ranker JSON")
    args = parser.parse_args()
    payload = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    model = load_reranker(args.weights) if args.weights else None
    samples = []
    for sample in payload["samples"]:
        started = perf_counter()
        reference = load_grayscale(str(args.dataset_dir / sample["reference_file"]))
        search = load_grayscale(str(args.dataset_dir / sample["search_file"]))
        if model:
            candidate, score, ambiguity_count = rerank_reference(reference, search, model)
            prediction_x, prediction_y = candidate.center_x, candidate.center_y
        else:
            result = locate_reference(reference, search)
            prediction_x, prediction_y, score, ambiguity_count = result.center_x, result.center_y, result.score, result.ambiguous_candidates
        elapsed_ms = (perf_counter() - started) * 1000
        dx, dy = prediction_x - sample["true_center_x"], prediction_y - sample["true_center_y"]
        error = (dx * dx + dy * dy) ** 0.5
        samples.append({
            "sample_id": sample["sample_id"], "prediction": [prediction_x, prediction_y],
            "ground_truth": [sample["true_center_x"], sample["true_center_y"]],
            "error_px": error, "latency_ms": elapsed_ms, "score": score,
            "ambiguous_candidates": ambiguity_count,
        })
    summary = {
        "model": "learned_ambiguity_aware_reranker" if model else "zero_mean_normalized_cross_correlation_multi_scale",
        "pairs": len(samples), "tolerance_px": args.tolerance_px,
        "accuracy_within_tolerance": sum(item["error_px"] <= args.tolerance_px for item in samples) / len(samples),
        "mean_error_px": sum(item["error_px"] for item in samples) / len(samples),
        "mean_latency_ms": sum(item["latency_ms"] for item in samples) / len(samples),
        "samples": samples,
    }
    rendered = json.dumps(summary, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
