"""Create a presentation-ready truth/prediction localization visual."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a labelled Drift-Sense localization example.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    results = json.loads(args.benchmark.read_text(encoding="utf-8"))
    sample = next(item for item in metadata["samples"] if item["sample_id"] == args.sample_id)
    prediction = next(item for item in results["samples"] if item["sample_id"] == args.sample_id)
    with Image.open(args.dataset_dir / sample["reference_file"]) as source:
        reference = source.convert("RGB").resize((300, 300), Image.Resampling.LANCZOS)
    with Image.open(args.dataset_dir / sample["search_file"]) as source:
        search = source.convert("RGB")
    draw = ImageDraw.Draw(search)
    truth = (sample["true_center_x"], sample["true_center_y"])
    predicted = tuple(prediction["prediction"])
    for point, color, label in ((truth, "lime", "truth"), (predicted, "red", "prediction")):
        x, y = point
        draw.ellipse((x - 14, y - 14, x + 14, y + 14), outline=color, width=4)
        draw.text((x + 18, y + 4), label, fill=color, stroke_width=1, stroke_fill="black")
    canvas = Image.new("RGB", (1300, 1060), "white")
    canvas.paste(search, (0, 0))
    canvas.paste(reference, (1000, 0))
    text = ImageDraw.Draw(canvas)
    text.text((20, 1012), f"{args.sample_id} | error={prediction['error_px']:.2f}px | green=true | red=predicted", fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == "__main__":
    main()
