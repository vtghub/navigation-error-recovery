"""Benchmark the Siamese CNN on a generated labelled dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from drift_sense.localization import load_grayscale
from infer_siamese import locate_siamese


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Siamese localization on generated pairs.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance-px", type=float, default=10.0)
    args = parser.parse_args()
    payload = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    samples = []
    for sample in payload["samples"]:
        started = perf_counter()
        result = locate_siamese(load_grayscale(str(args.dataset_dir / sample["reference_file"])), load_grayscale(str(args.dataset_dir / sample["search_file"])), args.weights, device=args.device)
        latency_ms = (perf_counter() - started) * 1000
        dx, dy = result["center_x"] - sample["true_center_x"], result["center_y"] - sample["true_center_y"]
        samples.append({"sample_id": sample["sample_id"], "prediction": [result["center_x"], result["center_y"]], "ground_truth": [sample["true_center_x"], sample["true_center_y"]], "error_px": (dx * dx + dy * dy) ** 0.5, "latency_ms": latency_ms, "score": result["score"], "ambiguous_candidates": result["candidates"]})
    output = {"model": "siamese_cnn_v1", "pairs": len(samples), "tolerance_px": args.tolerance_px, "accuracy_within_tolerance": sum(item["error_px"] <= args.tolerance_px for item in samples) / len(samples), "mean_error_px": sum(item["error_px"] for item in samples) / len(samples), "mean_latency_ms": sum(item["latency_ms"] for item in samples) / len(samples), "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
