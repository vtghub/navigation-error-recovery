"""Portable learned re-ranking for ambiguous periodic localization candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .localization import DEFAULT_ROTATION_CANDIDATES, LocalizationCandidate, _query_at_transform, refine_candidate_subpixel, retrieve_candidates


FEATURE_NAMES = ("raw_ncc", "gradient_ncc", "contrast_similarity", "edge_energy_similarity", "rotation_match")


def _ncc(left: np.ndarray, right: np.ndarray) -> float:
    left, right = left.astype(np.float32), right.astype(np.float32)
    left -= left.mean()
    right -= right.mean()
    denominator = np.sqrt(np.sum(left * left) * np.sum(right * right))
    return float(np.sum(left * right) / max(denominator, 1e-8))


def _gradient(image: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(image.astype(np.float32))
    return np.hypot(gx, gy)


def _rotated_query(reference: np.ndarray, scale: float, angle: float) -> np.ndarray:
    return _query_at_transform(reference, scale, angle)


def candidate_features(
    reference: np.ndarray,
    search: np.ndarray,
    candidate: LocalizationCandidate,
    *,
    angles: tuple[float, ...] = (-3.0, -1.5, 0.0, 1.5, 3.0),
    query_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, float, float]] | None = None,
) -> np.ndarray:
    """Calculate alignment and edge consistency features for one candidate."""
    x = int(round(candidate.center_x - candidate.width / 2))
    y = int(round(candidate.center_y - candidate.height / 2))
    patch = search[y:y + candidate.height, x:x + candidate.width]
    if patch.shape != (candidate.height, candidate.width):
        raise ValueError("candidate patch extends outside the search image")
    patch_gradient = _gradient(patch)
    patch_std = float(patch.std())
    patch_edge_mean = float(patch_gradient.mean())
    rotations: list[tuple[float, float, float, float]] = []
    for angle in angles:
        absolute_angle = candidate.rotation_deg + angle
        cache_key = (candidate.scale, absolute_angle)
        descriptor = query_cache.get(cache_key) if query_cache is not None else None
        if descriptor is None:
            query = _rotated_query(reference, candidate.scale, absolute_angle)
            query_gradient = _gradient(query)
            descriptor = (query, query_gradient, float(query.std()), float(query_gradient.mean()))
            if query_cache is not None:
                query_cache[cache_key] = descriptor
        query, query_gradient, query_std, query_edge_mean = descriptor
        raw = _ncc(query, patch)
        gradient = _ncc(query_gradient, patch_gradient)
        contrast = 1.0 - min(abs(query_std - patch_std) / max(query_std, 1.0), 1.0)
        edge_similarity = 1.0 - min(abs(query_edge_mean - patch_edge_mean) / max(query_edge_mean, 1.0), 1.0)
        rotations.append((raw, gradient, contrast, edge_similarity))
    best_index = int(np.argmax([item[0] + 0.35 * item[1] for item in rotations]))
    raw, gradient, contrast, edge_similarity = rotations[best_index]
    rotation_match = 1.0 - abs(angles[best_index]) / max(abs(angles[0]), abs(angles[-1]), 1.0)
    return np.asarray((raw, gradient, contrast, edge_similarity, rotation_match), dtype=np.float32)


@dataclass(frozen=True)
class LinearReranker:
    mean: list[float]
    std: list[float]
    weights: list[float]
    bias: float

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        normalized = (features - np.asarray(self.mean)) / np.asarray(self.std)
        logits = normalized @ np.asarray(self.weights) + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model_type": "linear", "feature_names": FEATURE_NAMES, **asdict(self)}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LinearReranker":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_type", "linear") != "linear":
            raise ValueError("weights do not contain a linear reranker")
        if tuple(payload.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("reranker weights use an incompatible feature schema")
        return cls(mean=payload["mean"], std=payload["std"], weights=payload["weights"], bias=payload["bias"])


@dataclass(frozen=True)
class MLPReranker:
    """Compact nonlinear scorer that remains portable as JSON weights."""

    mean: list[float]
    std: list[float]
    first_weights: list[list[float]]
    first_bias: list[float]
    second_weights: list[list[float]]
    second_bias: list[float]
    output_weights: list[float]
    output_bias: float

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (features - np.asarray(self.mean)) / np.asarray(self.std)
        one = np.maximum(x @ np.asarray(self.first_weights) + np.asarray(self.first_bias), 0.0)
        two = np.maximum(one @ np.asarray(self.second_weights) + np.asarray(self.second_bias), 0.0)
        logits = two @ np.asarray(self.output_weights) + self.output_bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model_type": "mlp", "feature_names": FEATURE_NAMES, **asdict(self)}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MLPReranker":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_type") != "mlp" or tuple(payload.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("weights do not contain a compatible MLP reranker")
        return cls(**{key: payload[key] for key in cls.__dataclass_fields__})


def load_reranker(path: Path) -> LinearReranker | MLPReranker:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return MLPReranker.load(path) if payload.get("model_type") == "mlp" else LinearReranker.load(path)


def fit_reranker(features: np.ndarray, labels: np.ndarray, *, epochs: int = 500, learning_rate: float = 0.08) -> LinearReranker:
    """Fit a class-balanced logistic re-ranker with gradient descent."""
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("features and labels must have matching 2-D / 1-D shapes")
    if labels.min() == labels.max():
        raise ValueError("training labels must contain both positive and negative candidates")
    mean = features.mean(axis=0)
    std = np.maximum(features.std(axis=0), 1e-6)
    x = (features - mean) / std
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    positive_weight = len(labels) / (2 * max(int(labels.sum()), 1))
    negative_weight = len(labels) / (2 * max(int((1 - labels).sum()), 1))
    sample_weight = np.where(labels > 0, positive_weight, negative_weight)
    for _ in range(epochs):
        probability = 1.0 / (1.0 + np.exp(-np.clip(x @ weights + bias, -60, 60)))
        residual = (probability - labels) * sample_weight
        weights -= learning_rate * (x.T @ residual) / len(labels)
        bias -= learning_rate * float(residual.mean())
    return LinearReranker(mean.tolist(), std.tolist(), weights.tolist(), float(bias))


def fit_mlp_reranker(
    features: np.ndarray, labels: np.ndarray, *, epochs: int = 1200, learning_rate: float = 0.01, seed: int = 2026
) -> MLPReranker:
    """Fit a small class-balanced ReLU MLP with deterministic Adam updates."""
    if labels.min() == labels.max():
        raise ValueError("training labels must contain both positive and negative candidates")
    mean, std = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    x, y = ((features - mean) / std).astype(np.float64), labels.astype(np.float64).reshape(-1, 1)
    rng = np.random.default_rng(seed)
    first_weights = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], 16))
    first_bias = np.zeros((1, 16))
    second_weights = rng.normal(0, np.sqrt(2 / 16), (16, 8))
    second_bias = np.zeros((1, 8))
    output_weights = rng.normal(0, np.sqrt(1 / 8), (8, 1))
    output_bias = np.zeros((1, 1))
    tensors = [first_weights, first_bias, second_weights, second_bias, output_weights, output_bias]
    first_moment, second_moment = [np.zeros_like(value) for value in tensors], [np.zeros_like(value) for value in tensors]
    pos_weight = len(labels) / (2 * max(int(labels.sum()), 1))
    neg_weight = len(labels) / (2 * max(int((1 - labels).sum()), 1))
    sample_weight = np.where(y > 0, pos_weight, neg_weight)
    for step in range(1, epochs + 1):
        pre_one = x @ first_weights + first_bias
        one = np.maximum(pre_one, 0)
        pre_two = one @ second_weights + second_bias
        two = np.maximum(pre_two, 0)
        probability = 1 / (1 + np.exp(-np.clip(two @ output_weights + output_bias, -60, 60)))
        delta = (probability - y) * sample_weight / len(y)
        grad_output_weights, grad_output_bias = two.T @ delta, delta.sum(axis=0, keepdims=True)
        delta_two = (delta @ output_weights.T) * (pre_two > 0)
        grad_second_weights, grad_second_bias = one.T @ delta_two, delta_two.sum(axis=0, keepdims=True)
        delta_one = (delta_two @ second_weights.T) * (pre_one > 0)
        gradients = [x.T @ delta_one, delta_one.sum(axis=0, keepdims=True), grad_second_weights, grad_second_bias, grad_output_weights, grad_output_bias]
        for index, gradient in enumerate(gradients):
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient
            second_moment[index] = 0.999 * second_moment[index] + 0.001 * gradient * gradient
            tensors[index] -= learning_rate * (first_moment[index] / (1 - 0.9 ** step)) / (np.sqrt(second_moment[index] / (1 - 0.999 ** step)) + 1e-8)
    return MLPReranker(mean.tolist(), std.tolist(), first_weights.tolist(), first_bias.ravel().tolist(), second_weights.tolist(), second_bias.ravel().tolist(), output_weights.ravel().tolist(), float(output_bias[0, 0]))


def rerank_reference(
    reference: np.ndarray,
    search: np.ndarray,
    model: LinearReranker | MLPReranker,
    *,
    per_scale: int = 20,
    rotation_candidates: tuple[float, ...] = DEFAULT_ROTATION_CANDIDATES,
    tie_delta: float = 0.002,
    refine_subpixel: bool = True,
) -> tuple[LocalizationCandidate, float, int]:
    candidates = retrieve_candidates(reference, search, per_scale=per_scale, rotation_candidates=rotation_candidates)
    query_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, float, float]] = {}
    features = np.vstack([candidate_features(reference, search, candidate, query_cache=query_cache) for candidate in candidates])
    probabilities = model.predict_proba(features)
    best = float(probabilities.max())
    # Center priority is a deterministic tie-break mandated by the challenge;
    # it must not override a meaningfully stronger learned match.
    near_best = [index for index, value in enumerate(probabilities) if value >= best - tie_delta]
    center_x, center_y = search.shape[1] / 2, search.shape[0] / 2
    chosen_index = min(
        near_best,
        key=lambda index: (
            (candidates[index].center_x - center_x) ** 2 + (candidates[index].center_y - center_y) ** 2,
            -probabilities[index],
        ),
    )
    selected = candidates[chosen_index]
    if refine_subpixel:
        selected = refine_candidate_subpixel(reference, search, selected)
    ordered = np.partition(probabilities, -2)
    second_probability = float(ordered[-2]) if len(probabilities) > 1 else 0.0
    # This is a separation confidence, not a calibration claim: a score close
    # to zero signals that periodic alternatives were nearly indistinguishable.
    confidence = float(1.0 - np.exp(-20.0 * max(float(probabilities[chosen_index]) - second_probability, 0.0)))
    return selected, confidence, len(near_best)
