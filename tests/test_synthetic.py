from __future__ import annotations

import tempfile
from contextlib import redirect_stdout
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from drift_sense.synthetic import generate_dataset
from validate_dataset import validate
from drift_sense.localization import _query_at_scale, locate_reference
from drift_sense.reranker import fit_reranker
from benchmark import main as benchmark_main


class SyntheticDatasetTests(unittest.TestCase):
    def test_generator_creates_valid_balanced_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            samples = generate_dataset(
                Path(temp_dir), architecture="both", num_pairs=4, seed=41,
                reference_size=200, search_size=300,
            )
            self.assertEqual(len(samples), 4)
            self.assertEqual([sample.architecture for sample in samples], ["dram", "finfet", "dram", "finfet"])
            self.assertEqual(validate(Path(temp_dir)), [])

    def test_generation_is_reproducible_from_seed(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            one = generate_dataset(Path(first), architecture="dram", num_pairs=1, seed=7, reference_size=200, search_size=300)
            two = generate_dataset(Path(second), architecture="dram", num_pairs=1, seed=7, reference_size=200, search_size=300)
            self.assertEqual(one[0].true_center_x, two[0].true_center_x)
            self.assertEqual(one[0].true_center_y, two[0].true_center_y)

    def test_heldout_profile_records_stronger_search_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            samples = generate_dataset(
                Path(temp_dir), architecture="dram", num_pairs=1, seed=6,
                reference_size=200, search_size=300, profile="heldout",
            )
            parameters = samples[0].parameters
            self.assertEqual(parameters["profile"], "heldout")
            self.assertGreater(float(parameters["search_gaussian_sigma"]), float(parameters["reference_gaussian_sigma"]))
            self.assertEqual(validate(Path(temp_dir)), [])

    def test_baseline_locates_a_scaled_nonperiodic_reference(self) -> None:
        rng = np.random.default_rng(4)
        reference = rng.normal(128, 35, size=(120, 120)).astype(np.float32)
        query = _query_at_scale(reference, 0.1)
        search = rng.normal(128, 8, size=(80, 90)).astype(np.float32)
        search[31:43, 52:64] = query
        result = locate_reference(reference, search, scale_candidates=(0.1,), ambiguity_delta=0.0)
        self.assertAlmostEqual(result.center_x, 58.0, places=1)
        self.assertAlmostEqual(result.center_y, 37.0, places=1)

    def test_reranker_learns_a_separable_candidate_score(self) -> None:
        features = np.asarray([[0.9, 0.8], [0.8, 0.7], [-0.4, -0.2], [-0.7, -0.6]], dtype=np.float32)
        model = fit_reranker(features, np.asarray([1, 1, 0, 0], dtype=np.float64), epochs=150)
        probabilities = model.predict_proba(features)
        self.assertGreater(float(probabilities[:2].mean()), float(probabilities[2:].mean()))

    def test_benchmark_creates_requested_output_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            generate_dataset(root / "dataset", architecture="dram", num_pairs=1, seed=9, reference_size=100, search_size=150)
            output = root / "nested" / "result.json"
            with patch("sys.argv", ["benchmark.py", "--dataset-dir", str(root / "dataset"), "--output", str(output)]):
                with redirect_stdout(io.StringIO()):
                    benchmark_main()
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
