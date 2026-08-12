"""Deterministic synthetic SEM-like pairs for navigation-error recovery.

Each sample contains a high-magnification reference capture and a 1000 x 1000
search capture.  The reference's clean physical pattern is reduced about 10x,
placed in the search frame, and then the two captures receive independent
sensor degradation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


Architecture = Literal["dram", "finfet"]
DatasetProfile = Literal["train", "heldout"]
GENERATOR_VERSION = "0.2.0"


PROFILE_RANGES: dict[DatasetProfile, dict[str, tuple[float, float]]] = {
    "train": {
        "rotation": (-2.0, 2.0), "target_scale": (0.94, 1.06),
        "reference_gaussian": (2.0, 4.0), "search_gaussian": (5.0, 9.0),
        "reference_speckle": (0.015, 0.035), "search_speckle": (0.05, 0.09),
        "reference_blur": (0.0, 0.55), "search_blur": (0.25, 1.05),
        "tile_gain": (0.93, 1.07), "tile_shift": (1.0, 2.0),
    },
    "heldout": {
        "rotation": (-3.5, 3.5), "target_scale": (0.90, 1.10),
        "reference_gaussian": (3.5, 6.5), "search_gaussian": (9.0, 15.0),
        "reference_speckle": (0.03, 0.06), "search_speckle": (0.09, 0.14),
        "reference_blur": (0.20, 0.90), "search_blur": (0.70, 1.70),
        "tile_gain": (0.88, 1.12), "tile_shift": (2.0, 3.0),
    },
}


@dataclass(frozen=True)
class PairMetadata:
    sample_id: str
    architecture: str
    reference_file: str
    search_file: str
    true_center_x: float
    true_center_y: float
    pattern_width: int
    pattern_height: int
    parameters: dict[str, float | int | str]


def _u8(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")


def _sample_layout(architecture: Architecture, rng: np.random.Generator) -> dict[str, float | int]:
    if architecture == "dram":
        return {
            "pitch": int(rng.integers(42, 64)),
            "line_width": int(rng.integers(4, 8)),
            "via_radius": int(rng.integers(4, 8)),
            "phase_x": int(rng.integers(0, 64)),
            "phase_y": int(rng.integers(0, 64)),
            "contrast": float(rng.uniform(150, 205)),
        }
    return {
        "pitch": int(rng.integers(28, 48)),
        "fin_width": int(rng.integers(3, 7)),
        "gate_width": int(rng.integers(9, 18)),
        "gate_spacing": int(rng.integers(170, 280)),
        "phase_x": int(rng.integers(0, 48)),
        "phase_y": int(rng.integers(0, 180)),
        "contrast": float(rng.uniform(155, 210)),
    }


def _draw_dram(size: int, p: dict[str, float | int], rng: np.random.Generator) -> Image.Image:
    image = Image.new("L", (size, size), color=30)
    draw = ImageDraw.Draw(image)
    pitch, width = int(p["pitch"]), int(p["line_width"])
    contrast = int(p["contrast"])
    phase_x, phase_y = int(p["phase_x"]), int(p["phase_y"])
    for x in range(phase_x % pitch - pitch, size + pitch, pitch):
        intensity = int(contrast + rng.integers(-12, 13))
        draw.rectangle((x, 0, x + width, size), fill=intensity)
    for y in range(phase_y % pitch - pitch, size + pitch, pitch):
        intensity = int(contrast + rng.integers(-12, 13))
        draw.rectangle((0, y, size, y + width), fill=intensity)
    radius = int(p["via_radius"])
    for x in range(phase_x % pitch - pitch, size + pitch, pitch):
        for y in range(phase_y % pitch - pitch, size + pitch, pitch):
            if rng.random() > 0.025:
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=235)
    return image


def _draw_finfet(size: int, p: dict[str, float | int], rng: np.random.Generator) -> Image.Image:
    image = Image.new("L", (size, size), color=28)
    draw = ImageDraw.Draw(image)
    pitch, width = int(p["pitch"]), int(p["fin_width"])
    contrast = int(p["contrast"])
    phase_x, phase_y = int(p["phase_x"]), int(p["phase_y"])
    for x in range(phase_x % pitch - pitch, size + pitch, pitch):
        intensity = int(contrast + rng.integers(-14, 15))
        draw.rectangle((x, 0, x + width, size), fill=intensity)
    gate_width, gate_spacing = int(p["gate_width"]), int(p["gate_spacing"])
    for y in range(phase_y % gate_spacing - gate_spacing, size + gate_spacing, gate_spacing):
        draw.rectangle((0, y, size, y + gate_width), fill=230)
        # Gate-end contacts create a larger contextual cue than a single fin.
        for x in range(phase_x % (pitch * 7), size + pitch * 7, pitch * 7):
            draw.rectangle((x, y - 5, x + pitch * 2, y + gate_width + 5), fill=245)
    return image


def _layout(size: int, architecture: Architecture, p: dict[str, float | int], rng: np.random.Generator) -> Image.Image:
    return _draw_dram(size, p, rng) if architecture == "dram" else _draw_finfet(size, p, rng)


def _edge_brighten(image: Image.Image, strength: float) -> Image.Image:
    array = np.asarray(image, dtype=np.float32)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=1.15)), dtype=np.float32)
    edge = np.maximum(array - blurred, 0.0)
    return _u8(array + strength * edge)


def _capture(
    clean: Image.Image,
    rng: np.random.Generator,
    *,
    gaussian_sigma: float,
    speckle_sigma: float,
    blur_radius: float,
    edge_strength: float,
) -> Image.Image:
    """Apply an independent simplified SEM capture model."""
    base = _edge_brighten(clean, edge_strength)
    if blur_radius:
        base = base.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    array = np.asarray(base, dtype=np.float32)
    multiplicative = rng.normal(loc=1.0, scale=speckle_sigma, size=array.shape)
    additive = rng.normal(loc=0.0, scale=gaussian_sigma, size=array.shape)
    return _u8(array * multiplicative + additive)


def _target_from_reference(
    reference_clean: Image.Image,
    rng: np.random.Generator,
    *,
    rotation_range: tuple[float, float],
    scale_range: tuple[float, float],
    min_size: int = 90,
    max_size: int = 125,
) -> tuple[Image.Image, float, float]:
    side = int(rng.integers(min_size, max_size + 1))
    target = reference_clean.resize((side, side), Image.Resampling.LANCZOS)
    rotation = float(rng.uniform(*rotation_range))
    scale = float(rng.uniform(*scale_range))
    transformed_side = max(70, int(round(side * scale)))
    target = target.resize((transformed_side, transformed_side), Image.Resampling.BICUBIC)
    # Keep the target footprint rectangular.  Expanding a rotated image exposes
    # a synthetic empty border that a localizer could exploit as a shortcut.
    return target.rotate(
        rotation, resample=Image.Resampling.BICUBIC, expand=False,
        fillcolor=int(np.asarray(target, dtype=np.float32).mean()),
    ), rotation, scale


def _tiled_low_magnification_field(
    reference_clean: Image.Image,
    rng: np.random.Generator,
    *,
    search_size: int,
    tile_gain_range: tuple[float, float],
    tile_shift_max: int,
    tile_size: int = 100,
) -> Image.Image:
    """Build a wider low-mag periodic field from the physical reference.

    This preserves the required tenfold relationship directly: both the target
    and every background tile are downsampled from the same high-mag layout.
    It deliberately creates difficult periodic decoys without adding a visible
    insertion boundary around the true target.
    """
    tile = np.asarray(
        reference_clean.resize((tile_size, tile_size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    offset_x, offset_y = int(rng.integers(0, tile_size)), int(rng.integers(0, tile_size))
    tiles_needed = search_size // tile_size + 3
    field = np.empty((tiles_needed * tile_size, tiles_needed * tile_size), dtype=np.float32)
    # Die structures repeat, but separate low-magnification captures have small
    # local gain, offset, and alignment changes.  This avoids an impossible
    # synthetic task containing perfectly identical decoys while retaining the
    # intended periodic ambiguity.
    for row in range(tiles_needed):
        for column in range(tiles_needed):
            shift_y, shift_x = int(rng.integers(-tile_shift_max, tile_shift_max + 1)), int(rng.integers(-tile_shift_max, tile_shift_max + 1))
            gain, bias = float(rng.uniform(*tile_gain_range)), float(rng.normal(0.0, 3.0))
            varied_tile = np.roll(tile, (shift_y, shift_x), axis=(0, 1)) * gain + bias
            y, x = row * tile_size, column * tile_size
            field[y:y + tile_size, x:x + tile_size] = varied_tile
    return _u8(field[offset_y:offset_y + search_size, offset_x:offset_x + search_size])


def _feather_insert(background: Image.Image, target: Image.Image, upper_left: tuple[int, int], feather_px: int = 3) -> Image.Image:
    """Insert the known target without giving away a hard rectangular seam."""
    canvas = np.asarray(background, dtype=np.float32).copy()
    patch = np.asarray(target, dtype=np.float32)
    height, width = patch.shape
    x, y = upper_left
    alpha_y = np.minimum(np.arange(height) + 1, np.arange(height, 0, -1)) / feather_px
    alpha_x = np.minimum(np.arange(width) + 1, np.arange(width, 0, -1)) / feather_px
    alpha = np.clip(np.minimum.outer(alpha_y, alpha_x), 0.0, 1.0)
    region = canvas[y:y + height, x:x + width]
    canvas[y:y + height, x:x + width] = alpha * patch + (1.0 - alpha) * region
    return _u8(canvas)


def generate_pair(
    architecture: Architecture,
    rng: np.random.Generator,
    *,
    reference_size: int = 1000,
    search_size: int = 1000,
    profile: DatasetProfile = "train",
) -> tuple[Image.Image, Image.Image, dict[str, float | int | str]]:
    """Generate a reference/search pair and its ground-truth placement."""
    ranges = PROFILE_RANGES[profile]
    parameters = _sample_layout(architecture, rng)
    reference_clean = _layout(reference_size, architecture, parameters, rng)
    target_clean, rotation_deg, target_scale = _target_from_reference(
        reference_clean, rng, rotation_range=ranges["rotation"], scale_range=ranges["target_scale"],
    )

    # Build a matching low-magnification periodic field, then inject the exact
    # physical target.  The image remains ambiguous at individual-cell scale.
    search_clean = _tiled_low_magnification_field(
        reference_clean, rng, search_size=search_size, tile_gain_range=ranges["tile_gain"],
        tile_shift_max=int(ranges["tile_shift"][1]),
    )
    target_width, target_height = target_clean.size
    margin = max(20, target_width // 2 + 2)
    center_x = int(rng.integers(margin, search_size - margin))
    center_y = int(rng.integers(margin, search_size - margin))
    upper_left = (center_x - target_width // 2, center_y - target_height // 2)
    search_clean = _feather_insert(search_clean, target_clean, upper_left)

    reference_gaussian, reference_speckle = float(rng.uniform(*ranges["reference_gaussian"])), float(rng.uniform(*ranges["reference_speckle"]))
    search_gaussian, search_speckle = float(rng.uniform(*ranges["search_gaussian"])), float(rng.uniform(*ranges["search_speckle"]))
    reference_blur, search_blur = float(rng.uniform(*ranges["reference_blur"])), float(rng.uniform(*ranges["search_blur"]))
    reference = _capture(reference_clean, rng, gaussian_sigma=reference_gaussian, speckle_sigma=reference_speckle, blur_radius=reference_blur, edge_strength=0.65)
    search = _capture(search_clean, rng, gaussian_sigma=search_gaussian, speckle_sigma=search_speckle, blur_radius=search_blur, edge_strength=0.72)
    return reference, search, {
        **parameters,
        "true_center_x": float(center_x),
        "true_center_y": float(center_y),
        "pattern_width": target_width,
        "pattern_height": target_height,
        "tile_gain_min": ranges["tile_gain"][0],
        "tile_gain_max": ranges["tile_gain"][1],
        "profile": profile,
        "rotation_deg": rotation_deg,
        "target_scale": target_scale,
        "reference_gaussian_sigma": reference_gaussian,
        "search_gaussian_sigma": search_gaussian,
        "reference_speckle_sigma": reference_speckle,
        "search_speckle_sigma": search_speckle,
        "reference_blur_radius": reference_blur,
        "search_blur_radius": search_blur,
    }


def generate_dataset(
    output_dir: Path,
    *,
    architecture: Literal["dram", "finfet", "both"],
    num_pairs: int,
    seed: int,
    reference_size: int = 1000,
    search_size: int = 1000,
    profile: DatasetProfile = "train",
) -> list[PairMetadata]:
    if num_pairs < 1:
        raise ValueError("num_pairs must be at least 1")
    rng = np.random.default_rng(seed)
    references_dir, searches_dir = output_dir / "references", output_dir / "searches"
    references_dir.mkdir(parents=True, exist_ok=True)
    searches_dir.mkdir(parents=True, exist_ok=True)
    metadata: list[PairMetadata] = []
    choices: list[Architecture] = ["dram", "finfet"] if architecture == "both" else [architecture]
    for index in range(num_pairs):
        style = choices[index % len(choices)]
        reference, search, info = generate_pair(
            style, rng, reference_size=reference_size, search_size=search_size, profile=profile,
        )
        sample_id = f"{index:04d}_{style}"
        reference_file, search_file = f"references/{sample_id}.png", f"searches/{sample_id}.png"
        reference.save(output_dir / reference_file)
        search.save(output_dir / search_file)
        parameters = {k: v for k, v in info.items() if not k.startswith("true_") and not k.startswith("pattern_")}
        metadata.append(PairMetadata(
            sample_id=sample_id, architecture=style, reference_file=reference_file,
            search_file=search_file, true_center_x=info["true_center_x"], true_center_y=info["true_center_y"],
            pattern_width=int(info["pattern_width"]), pattern_height=int(info["pattern_height"]),
            parameters=parameters,
        ))
    payload = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "reference_size": reference_size,
        "search_size": search_size,
        "profile": profile,
        "profile_ranges": PROFILE_RANGES[profile],
        "captures": {
            "reference": "independent low-noise SEM-inspired capture",
            "search": "independent higher-noise SEM-inspired capture",
        },
        "samples": [asdict(item) for item in metadata],
    }
    (output_dir / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return metadata
