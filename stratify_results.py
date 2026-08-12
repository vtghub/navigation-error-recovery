"""Summarize held-out localization quality by architecture and degradation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _bin_rotation(value: float) -> str:
    absolute = abs(value)
    return "low (<1.2°)" if absolute < 1.2 else "medium (<2.5°)" if absolute < 2.5 else "high (>=2.5°)"


def _bin_noise(value: float) -> str:
    return "moderate (<9)" if value < 9 else "high (<12)" if value < 12 else "severe (>=12)"


def _summary(rows: list[dict], tolerance: float) -> dict:
    return {
        "pairs": len(rows),
        "within_tolerance": sum(row["error_px"] <= tolerance for row in rows) / len(rows),
        "mean_error_px": sum(row["error_px"] for row in rows) / len(rows),
        "mean_latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified metrics from a result JSON and dataset metadata.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    by_id = {sample["sample_id"]: sample for sample in metadata["samples"]}
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in results["samples"]:
        sample = by_id[row["sample_id"]]
        parameters = sample["parameters"]
        groups[f"architecture/{sample['architecture']}"] .append(row)
        groups[f"rotation/{_bin_rotation(float(parameters.get('rotation_deg', 0.0)))}"] .append(row)
        groups[f"search_noise/{_bin_noise(float(parameters.get('search_gaussian_sigma', 0.0)))}"] .append(row)
        groups[f"ambiguity/{'single' if row['ambiguous_candidates'] <= 1 else 'multiple'}"] .append(row)
    output = {
        "model": results["model"], "tolerance_px": results["tolerance_px"],
        "overall": _summary(results["samples"], results["tolerance_px"]),
        "strata": {name: _summary(rows, results["tolerance_px"]) for name, rows in sorted(groups.items())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
