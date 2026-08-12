"""Run a clean, evaluator-style smoke check for the repository contract."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = (
    "README.md", "requirements.txt", "generate_dataset.py", "validate_dataset.py",
    "infer.py", "benchmark.py", "references.md", "models/reranker.json",
)


def run(*arguments: str) -> str:
    completed = subprocess.run(
        [sys.executable, *arguments], cwd=ROOT, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    return completed.stdout


def main() -> None:
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("Missing required submission files: " + ", ".join(missing))
    with tempfile.TemporaryDirectory(prefix="drift-sense-verify-") as directory:
        dataset = Path(directory) / "dataset"
        run("generate_dataset.py", "--architecture", "both", "--profile", "train", "--num-pairs", "2", "--reference-size", "200", "--search-size", "300", "--output-dir", str(dataset), "--seed", "99")
        run("validate_dataset.py", "--dataset-dir", str(dataset))
        payload = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
        sample = payload["samples"][0]
        output = run(
            "infer.py", "--weights", "models/reranker.json", "--reference", str(dataset / sample["reference_file"]),
            "--search", str(dataset / sample["search_file"]), "--json",
        )
        result = json.loads(output)
        if not (0 <= result["center_x"] < 300 and 0 <= result["center_y"] < 300):
            raise SystemExit("Inference returned an out-of-frame coordinate")
    print("Submission smoke check passed")


if __name__ == "__main__":
    main()
