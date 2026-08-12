"""Choose a deterministic, held-out confidence escalation rule.

The reranker score is a candidate-separation measure, not a probability. This
tool selects the largest accepted subset whose empirical precision meets the
requested target. A zero-coverage result is meaningful: it says the current
score is not safe for automatic acceptance under that profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a separation-confidence threshold.")
    parser.add_argument("--results", type=Path, required=True, help="JSON produced by benchmark.py")
    parser.add_argument("--target-precision", type=float, default=0.80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.target_precision <= 1.0:
        raise ValueError("--target-precision must be in (0, 1]")
    results = json.loads(args.results.read_text(encoding="utf-8"))
    tolerance = float(results["tolerance_px"])
    samples = results["samples"]
    thresholds = sorted({float(sample["score"]) for sample in samples}, reverse=True)
    options = []
    for threshold in thresholds:
        accepted = [sample for sample in samples if float(sample["score"]) >= threshold]
        correct = sum(float(sample["error_px"]) <= tolerance for sample in accepted)
        options.append({
            "threshold": threshold,
            "coverage": len(accepted) / len(samples),
            "accepted_pairs": len(accepted),
            "precision_within_tolerance": correct / len(accepted),
        })
    viable = [option for option in options if option["precision_within_tolerance"] >= args.target_precision]
    selected = max(viable, key=lambda option: option["coverage"]) if viable else {
        "threshold": 1.0000001,
        "coverage": 0.0,
        "accepted_pairs": 0,
        "precision_within_tolerance": None,
    }
    report = {
        "source_results": str(args.results),
        "target_precision": args.target_precision,
        "tolerance_px": tolerance,
        "selected_policy": selected,
        "escalation_rule": "Automatically accept only score >= threshold; otherwise escalate for review.",
        "warning": None if viable else "No non-empty held-out subset met the requested precision target.",
        "threshold_table": options,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
