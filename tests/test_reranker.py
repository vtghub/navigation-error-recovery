from __future__ import annotations

import unittest

import numpy as np

from drift_sense.localization import LocalizationCandidate
from drift_sense.localization import quadratic_peak_offset
from drift_sense.reranker import LinearReranker, fit_mlp_reranker


class RerankerTests(unittest.TestCase):
    def test_probability_preserves_a_meaningful_margin(self) -> None:
        model = LinearReranker(mean=[0.0], std=[1.0], weights=[4.0], bias=0.0)
        probabilities = model.predict_proba(np.asarray([[0.9], [0.1]], dtype=np.float32))
        self.assertGreater(float(probabilities[0] - probabilities[1]), 0.2)

    def test_candidate_schema_supports_center_tiebreak(self) -> None:
        candidate = LocalizationCandidate(500.0, 500.0, 0.9, 0.1, 100, 100)
        self.assertEqual((candidate.center_x, candidate.center_y), (500.0, 500.0))

    def test_mlp_learns_a_nonlinear_xor_score(self) -> None:
        features = np.asarray([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.float32)
        labels = np.asarray([0, 0, 1, 1], dtype=np.float64)
        model = fit_mlp_reranker(features, labels, epochs=1000, learning_rate=0.02)
        scores = model.predict_proba(features)
        self.assertGreater(float(scores[[2, 3]].mean()), float(scores[[0, 1]].mean()))

    def test_quadratic_peak_offset_recovers_fractional_maximum(self) -> None:
        # f(x) = -(x - 0.25)^2 sampled at x = -1, 0, 1.
        self.assertAlmostEqual(quadratic_peak_offset(-1.5625, -0.0625, -0.5625), 0.25, places=5)
