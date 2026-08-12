"""Build a compact, reproducible manifest for the final submission evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the Drift-Sense evidence manifest.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent
    visual_paths = [
        root / "results" / "0009_finfet-success.png",
        root / "results" / "0017_finfet-failure.png",
    ]
    missing = [str(path) for path in visual_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing visual evidence: {missing}")
    bundle = {
        "project": "Drift-Sense: AI-Powered Navigation-Error Recovery for Wafer Inspection Tools",
        "pairs_evaluated": results["pairs"],
        "coordinate_outputs": len(results["samples"]),
        "tolerance_px": results["tolerance_px"],
        "accuracy_within_tolerance": results["accuracy_within_tolerance"],
        "mean_error_px": results["mean_error_px"],
        "mean_latency_ms": results["mean_latency_ms"],
        "calibration": calibration["selected_policy"],
        "calibration_warning": calibration["warning"],
        "visual_evidence": [str(path.relative_to(root)) for path in visual_paths],
        "source_documents": [
            "docs/IMPLEMENTATION_PLAN.md",
            "docs/MEMORY.md",
            "docs/DIAGRAMS.md",
            "docs/DEMO_VIDEO_SCRIPT.md",
            "docs/SUBMISSION_SLIDES.md",
        ],
        "reproduce": [
            "python validate_dataset.py --dataset-dir data/v2/heldout",
            "python benchmark.py --dataset-dir data/v2/heldout --weights models/reranker.json --output results/heldout-v2.json",
            "python calibrate_confidence.py --results results/heldout-v2.json --output results/confidence-calibration.json",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()
