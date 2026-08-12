"""Fast, dependency-light coarse localizer for the Drift-Sense baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image


# Fast default around the nominal 10x relationship. Wider scale sweeps can be
# supplied explicitly for offline experiments, but did not justify their
# inference-time cost in the initial held-out experiment.
DEFAULT_SCALE_CANDIDATES = (0.09, 0.095, 0.10, 0.105, 0.11, 0.115, 0.12, 0.125)
# Keep the CPU baseline fast. The wider preset spans the hard profile's
# documented rotation range, but costs five NCC sweeps rather than one.
DEFAULT_ROTATION_CANDIDATES = (0.0,)
ROTATION_AWARE_CANDIDATES = (-3.5, -2.0, 0.0, 2.0, 3.5)


@dataclass(frozen=True)
class LocalizationResult:
    center_x: float
    center_y: float
    score: float
    scale: float
    ambiguous_candidates: int


@dataclass(frozen=True)
class LocalizationCandidate:
    center_x: float
    center_y: float
    score: float
    scale: float
    width: int
    height: int
    rotation_deg: float = 0.0


def load_grayscale(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def _rect_sums(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return the sum of every height-by-width valid window."""
    integral = np.pad(image, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    return (
        integral[height:, width:]
        - integral[:-height, width:]
        - integral[height:, :-width]
        + integral[:-height, :-width]
    )


def _normalized_correlation(search: np.ndarray, query: np.ndarray) -> np.ndarray:
    """FFT accelerated zero-mean normalized cross-correlation."""
    query = query.astype(np.float32)
    query -= query.mean()
    query_energy = float(np.sum(query * query))
    if query_energy < 1e-8:
        raise ValueError("reference query has no usable contrast")
    height, width = query.shape
    fft_shape = (search.shape[0] + height - 1, search.shape[1] + width - 1)
    numerator_full = np.fft.irfftn(
        np.fft.rfftn(search, fft_shape, axes=(0, 1)) * np.fft.rfftn(query[::-1, ::-1], fft_shape, axes=(0, 1)),
        fft_shape, axes=(0, 1),
    ).real
    numerator = numerator_full[height - 1:search.shape[0], width - 1:search.shape[1]]
    local_sum = _rect_sums(search, height, width)
    local_sum_sq = _rect_sums(search * search, height, width)
    pixel_count = height * width
    local_energy = np.maximum(local_sum_sq - (local_sum * local_sum) / pixel_count, 1e-8)
    return numerator / np.sqrt(local_energy * query_energy)


def quadratic_peak_offset(left: float, center: float, right: float) -> float:
    """Estimate a 1-D sub-pixel peak offset from three correlation scores."""
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-8:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.75, 0.75))


def refine_candidate_subpixel(
    reference: np.ndarray, search: np.ndarray, candidate: LocalizationCandidate
) -> LocalizationCandidate:
    """Refine a selected candidate using a local quadratic NCC peak fit."""
    query = _query_at_transform(reference, candidate.scale, candidate.rotation_deg)
    scores = _normalized_correlation(search, query)
    x = int(round(candidate.center_x - candidate.width / 2))
    y = int(round(candidate.center_y - candidate.height / 2))
    if not (1 <= x < scores.shape[1] - 1 and 1 <= y < scores.shape[0] - 1):
        return candidate
    center = float(scores[y, x])
    offset_x = quadratic_peak_offset(float(scores[y, x - 1]), center, float(scores[y, x + 1]))
    offset_y = quadratic_peak_offset(float(scores[y - 1, x]), center, float(scores[y + 1, x]))
    return LocalizationCandidate(
        candidate.center_x + offset_x, candidate.center_y + offset_y, center,
        candidate.scale, candidate.width, candidate.height, candidate.rotation_deg,
    )


def _query_at_scale(reference: np.ndarray, scale: float) -> np.ndarray:
    size = max(12, int(round(reference.shape[1] * scale))), max(12, int(round(reference.shape[0] * scale)))
    image = Image.fromarray(np.clip(reference, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)


def _query_at_transform(reference: np.ndarray, scale: float, rotation_deg: float) -> np.ndarray:
    query = _query_at_scale(reference, scale)
    if rotation_deg == 0.0:
        return query
    image = Image.fromarray(np.clip(query, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(
        image.rotate(rotation_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=int(query.mean())),
        dtype=np.float32,
    )


def _periodic_peak_candidates(
    scores: np.ndarray,
    *,
    width: int,
    height: int,
    ambiguity_delta: float,
    limit: int = 128,
) -> list[tuple[float, int, int]]:
    """Select separated high-scoring peaks, rather than adjacent pixels."""
    flat = scores.ravel()
    count = min(limit, flat.size)
    top_indices = np.argpartition(flat, -count)[-count:]
    ordered = top_indices[np.argsort(flat[top_indices])[::-1]]
    best = float(flat[ordered[0]])
    selected: list[tuple[float, int, int]] = []
    minimum_distance_sq = max(16, min(width, height) // 3) ** 2
    for index in ordered:
        score = float(flat[index])
        if score < best - ambiguity_delta:
            break
        y, x = (int(value) for value in np.unravel_index(index, scores.shape))
        if all((x - peak_x) ** 2 + (y - peak_y) ** 2 >= minimum_distance_sq for _, peak_x, peak_y in selected):
            selected.append((score, x, y))
    return selected


def retrieve_candidates(
    reference: np.ndarray,
    search: np.ndarray,
    *,
    scale_candidates: Iterable[float] = DEFAULT_SCALE_CANDIDATES,
    rotation_candidates: Iterable[float] = DEFAULT_ROTATION_CANDIDATES,
    per_scale: int = 20,
) -> list[LocalizationCandidate]:
    """Retrieve separated high-scoring sites for a later learned re-ranker."""
    if search.ndim != 2 or reference.ndim != 2:
        raise ValueError("reference and search must be single-channel arrays")
    candidates: list[LocalizationCandidate] = []
    for scale in scale_candidates:
        for rotation_deg in rotation_candidates:
            query = _query_at_transform(reference, scale, rotation_deg)
            height, width = query.shape
            if height >= search.shape[0] or width >= search.shape[1]:
                continue
            scores = _normalized_correlation(search, query)
            # A wide threshold admits the requested count; the NMS keeps periodic
            # alternatives distinct instead of returning adjacent pixels.
            peaks = _periodic_peak_candidates(
                scores, width=width, height=height, ambiguity_delta=2.0, limit=per_scale * 25,
            )[:per_scale]
            candidates.extend(
                LocalizationCandidate(
                    float(x + width / 2), float(y + height / 2), score,
                    float(scale), width, height, float(rotation_deg),
                )
                for score, x, y in peaks
            )
    if not candidates:
        raise ValueError("no scale candidate fits within the search image")
    return candidates


def locate_reference(
    reference: np.ndarray,
    search: np.ndarray,
    *,
    scale_candidates: Iterable[float] = DEFAULT_SCALE_CANDIDATES,
    rotation_candidates: Iterable[float] = DEFAULT_ROTATION_CANDIDATES,
    ambiguity_delta: float = 0.012,
) -> LocalizationResult:
    """Locate a roughly 10x-shrunken reference in a search image.

    All peaks within ``ambiguity_delta`` of the strongest score are treated as
    valid periodic alternatives.  The required deterministic policy selects the
    candidate nearest the search image center.
    """
    candidates = retrieve_candidates(
        reference, search, scale_candidates=scale_candidates,
        rotation_candidates=rotation_candidates, per_scale=128,
    )
    best_score = max(item.score for item in candidates)

    # Include all near-equivalent separated local maxima. This makes the
    # center-priority policy meaningful on periodic data.
    near_best = [item for item in candidates if item.score >= best_score - ambiguity_delta]
    search_center_x, search_center_y = search.shape[1] / 2, search.shape[0] / 2
    selected = min(
        near_best,
        key=lambda item: ((item.center_x - search_center_x) ** 2 + (item.center_y - search_center_y) ** 2, -item.score),
    )
    return LocalizationResult(
        center_x=selected.center_x, center_y=selected.center_y, score=selected.score,
        scale=selected.scale, ambiguous_candidates=len(near_best),
    )
