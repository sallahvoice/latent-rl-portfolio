"""Unit tests for statistical uncertainty and bootstrap functions."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statistical_tests import (
    compute_metrics_from_returns,
    compute_psr,
    moving_block_bootstrap,
)


class StatisticalTests(unittest.TestCase):
    def test_compute_metrics_from_returns_sanity(self):
        # 252 days of 0.1% daily return with zero variance
        returns = np.full(252, 0.001, dtype=np.float64)
        m = compute_metrics_from_returns(returns)
        self.assertAlmostEqual(m["cumulative_return"], (1.001 ** 252) - 1.0, places=6)
        self.assertAlmostEqual(m["max_drawdown"], 0.0, places=6)

    def test_psr_positive_vs_zero_benchmark(self):
        # Generates strong positive Sharpe series
        rng = np.random.default_rng(123)
        returns = rng.normal(loc=0.002, scale=0.01, size=250)
        psr_info = compute_psr(returns, benchmark_annualized_sharpe=0.0)
        self.assertGreater(psr_info["annualized_sharpe"], 1.5)
        self.assertGreater(psr_info["psr"], 0.95)
        self.assertGreater(psr_info["z_stat"], 1.645)

    def test_moving_block_bootstrap_shapes_and_reproducibility(self):
        series_dict = {
            "strategy_a": np.linspace(0.0001, 0.001, 50),
            "strategy_b": np.linspace(0.0002, 0.0008, 50),
        }
        stats1, diffs1 = moving_block_bootstrap(series_dict, block_size=5, n_boot=100, seed=99)
        stats2, diffs2 = moving_block_bootstrap(series_dict, block_size=5, n_boot=100, seed=99)

        self.assertEqual(len(stats1["strategy_a"]["sharpe"]), 100)
        self.assertEqual(len(stats1["strategy_a"]["cum_ret"]), 100)
        np.testing.assert_allclose(stats1["strategy_a"]["sharpe"], stats2["strategy_a"]["sharpe"])


if __name__ == "__main__":
    unittest.main()
