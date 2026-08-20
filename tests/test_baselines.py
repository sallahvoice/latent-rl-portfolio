"""Unit tests for sticky HMM and soft-allocation additions to baselines."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import apply_stickiness  # noqa: E402


class ApplyStickinessTests(unittest.TestCase):
    """Tests for the apply_stickiness transition-matrix blending function."""

    def _random_stochastic_matrix(self, n: int = 2, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        raw = rng.random((n, n))
        return raw / raw.sum(axis=1, keepdims=True)

    def test_zero_stickiness_is_noop(self):
        transmat = self._random_stochastic_matrix(2)
        result = apply_stickiness(transmat, 0.0)
        np.testing.assert_allclose(result, transmat, atol=1e-12)

    def test_rows_sum_to_one_for_various_stickiness(self):
        for stickiness in (0.01, 0.05, 0.1, 0.5, 0.9, 0.99):
            for n in (2, 3):
                transmat = self._random_stochastic_matrix(n, seed=n * 100 + int(stickiness * 1000))
                result = apply_stickiness(transmat, stickiness)
                row_sums = result.sum(axis=1)
                np.testing.assert_allclose(row_sums, 1.0, atol=1e-12,
                    err_msg=f"Rows don't sum to 1 for stickiness={stickiness}, n={n}")

    def test_one_is_absorbing(self):
        for n in (2, 3):
            transmat = self._random_stochastic_matrix(n, seed=n)
            result = apply_stickiness(transmat, 1.0)
            np.testing.assert_allclose(result, np.eye(n), atol=1e-12,
                err_msg=f"stickiness=1.0 should produce identity for n={n}")

    def test_increases_self_transitions(self):
        transmat = np.array([[0.7, 0.3], [0.2, 0.8]])
        result = apply_stickiness(transmat, 0.1)
        # Diagonal should increase
        self.assertGreater(result[0, 0], transmat[0, 0])
        self.assertGreater(result[1, 1], transmat[1, 1])

    def test_output_entries_are_non_negative(self):
        transmat = self._random_stochastic_matrix(3, seed=99)
        for stickiness in (0.01, 0.5, 0.99):
            result = apply_stickiness(transmat, stickiness)
            self.assertTrue(np.all(result >= 0),
                f"Negative entry found for stickiness={stickiness}")

    def test_2x2_manual_computation(self):
        transmat = np.array([[0.7, 0.3], [0.2, 0.8]])
        s = 0.05
        expected_row0 = (1 - s) * np.array([0.7, 0.3]) + s * np.array([1.0, 0.0])
        expected_row0 /= expected_row0.sum()
        result = apply_stickiness(transmat, s)
        np.testing.assert_allclose(result[0], expected_row0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
