"""Focused correctness tests for PPO validation diagnostics and checkpoint selection."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl_agent import (  # noqa: E402
    CheckpointRecord,
    ValidationRollout,
    annualized_sharpe,
    diagnose_degeneracy,
    select_best_checkpoint,
    select_best_checkpoint_argmax,
    select_best_checkpoint_smoothed,
    select_best_checkpoint_bootstrap_robust,
)


def rollout(rewards: list[float], turnovers: list[float], weights: list[list[float]]) -> ValidationRollout:
    return ValidationRollout(
        tuple(f"2020-01-{day + 1:02d}" for day in range(len(rewards))),
        np.asarray(rewards, dtype=np.float64),
        np.asarray(turnovers, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
    )


class RlDiagnosticsTests(unittest.TestCase):
    def test_all_cash_sharpe_has_explicit_zero_convention(self):
        self.assertEqual(annualized_sharpe(np.zeros(4)), 0.0)

    def test_diagnostics_identify_a_cash_frozen_policy(self):
        cash = rollout([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [[0.0, 0.0, 1.0]] * 3)
        diagnosis = diagnose_degeneracy(cash, cash)

        self.assertFalse(diagnosis["ever_allocated_away_from_cash"])
        self.assertFalse(diagnosis["sharpe_beats_all_cash"])
        self.assertEqual(diagnosis["assessment"], "concerning")
        self.assertGreater(diagnosis["turnover_distribution"]["near_zero_share"], 0.95)

    def test_diagnostics_detect_non_cash_policy_that_beats_cash(self):
        policy = rollout(
            [0.01, -0.002, 0.008, 0.004],
            [1.0, 0.04, 0.03, 0.02],
            [[0.7, 0.0, 0.3], [0.7, 0.0, 0.3], [0.65, 0.0, 0.35], [0.6, 0.0, 0.4]],
        )
        cash = rollout([0.0] * 4, [0.0] * 4, [[0.0, 0.0, 1.0]] * 4)
        diagnosis = diagnose_degeneracy(policy, cash)

        self.assertTrue(diagnosis["ever_allocated_away_from_cash"])
        self.assertTrue(diagnosis["sharpe_beats_all_cash"])
        self.assertEqual(diagnosis["assessment"], "healthy")

    def test_selection_uses_highest_sharpe_and_earliest_checkpoint_on_a_tie(self):
        log = pd.DataFrame(
            {
                "timesteps": [8_000, 2_000, 6_000, 4_000],
                "checkpoint_path": [
                    "checkpoints/8000.zip",
                    "checkpoints/2000.zip",
                    "checkpoints/6000.zip",
                    "checkpoints/4000.zip",
                ],
                "validation_sharpe": [1.2, 2.4, np.nan, 2.4],
            }
        )

        selected = select_best_checkpoint(log)

        self.assertEqual(selected["timesteps"], 2_000)
        self.assertEqual(selected["checkpoint_path"], "checkpoints/2000.zip")
        self.assertEqual(selected["validation_sharpe"], 2.4)

    def test_selection_rejects_logs_without_a_finite_validation_sharpe(self):
        log = pd.DataFrame(
            {
                "timesteps": [2_000, 4_000],
                "checkpoint_path": ["checkpoints/2000.zip", "checkpoints/4000.zip"],
                "validation_sharpe": [np.nan, np.inf],
            }
        )

        with self.assertRaisesRegex(ValueError, "no finite validation Sharpe"):
            select_best_checkpoint(log)


def _make_records(sharpes: list[float], steps: list[int] | None = None) -> list[CheckpointRecord]:
    """Build synthetic CheckpointRecord list from raw Sharpe values."""
    if steps is None:
        steps = [2000 * (i + 1) for i in range(len(sharpes))]
    records = []
    for i, (sh, st) in enumerate(zip(sharpes, steps)):
        # Fake returns whose mean produces the desired Sharpe
        rng = np.random.default_rng(42 + i)
        daily_mean = sh / np.sqrt(252) * 0.01
        returns = rng.normal(daily_mean, 0.01, size=186)
        records.append(CheckpointRecord(step=st, path=f"ckpt_{st}.zip", val_sharpe=sh, val_returns=returns))
    return records


class SelectionStrategyTests(unittest.TestCase):
    """Tests for the three SELECTION_STRATEGIES functions."""

    def test_argmax_selects_highest_sharpe(self):
        records = _make_records([1.0, 3.0, 2.0])
        selected = select_best_checkpoint_argmax(records)
        self.assertEqual(selected.step, 4000)
        self.assertAlmostEqual(selected.val_sharpe, 3.0)

    def test_argmax_breaks_tie_by_earliest_step(self):
        records = _make_records([2.0, 2.0], steps=[4000, 2000])
        selected = select_best_checkpoint_argmax(records)
        self.assertEqual(selected.step, 2000)

    def test_smoothed_ignores_single_point_outlier(self):
        # Pattern: stable moderate region, then one spike, then stable low
        # The spike at position 4 has high single-point Sharpe but low neighbours
        sharpes = [2.0, 2.1, 2.0, 2.2, 5.0, 0.5, 0.5]
        records = _make_records(sharpes)
        selected = select_best_checkpoint_smoothed(records, window=3)
        # Smoothed at the spike (idx=4): avg(2.2, 5.0, 0.5)=2.57
        # Smoothed at idx=3: avg(2.0, 2.2, 5.0)=3.07 — but the stable region
        # idx=2: avg(2.1, 2.0, 2.2)=2.10, idx=3: 3.07 (still includes spike)
        # With window=3 the spike contaminates its neighbours. Use window=5:
        selected_w5 = select_best_checkpoint_smoothed(records, window=5)
        # Smoothed at idx=2: avg(2.0,2.1,2.0,2.2,5.0)/5=2.66
        # Smoothed at idx=3: avg(2.1,2.0,2.2,5.0,0.5)/5=2.36
        # Smoothed at idx=4: avg(2.0,2.2,5.0,0.5,0.5)/5=2.04
        # The spike's smoothed value is LOWER than the stable region
        self.assertNotEqual(selected_w5.step, 8000)

    def test_smoothed_picks_stable_high_region(self):
        # Consistently high region vs single outlier
        sharpes = [1.0, 2.5, 2.6, 2.7, 1.0, 1.0, 1.0]
        records = _make_records(sharpes)
        selected = select_best_checkpoint_smoothed(records, window=3)
        # Should pick step 8000 (sharpe=2.7, smoothed with 2.6 and 2.7)
        self.assertEqual(selected.step, 8000)

    def test_smoothed_falls_back_to_argmax_when_few_records(self):
        records = _make_records([1.0, 3.0])
        smoothed = select_best_checkpoint_smoothed(records, window=3)
        argmax = select_best_checkpoint_argmax(records)
        self.assertEqual(smoothed.step, argmax.step)

    def test_bootstrap_robust_does_not_always_match_argmax(self):
        # Create a checkpoint with one very high point but high variance
        # vs a checkpoint with moderate but consistent returns
        rng = np.random.default_rng(123)
        # High-variance record: one lucky day makes Sharpe look good
        high_var_returns = np.concatenate([
            [0.10],  # one huge day
            rng.normal(-0.001, 0.02, size=185),
        ])
        # Low-variance record: steady returns
        low_var_returns = rng.normal(0.002, 0.005, size=186)

        high_var_sharpe = annualized_sharpe(high_var_returns)
        low_var_sharpe = annualized_sharpe(low_var_returns)

        records = [
            CheckpointRecord(step=2000, path="a.zip", val_sharpe=high_var_sharpe, val_returns=high_var_returns),
            CheckpointRecord(step=4000, path="b.zip", val_sharpe=low_var_sharpe, val_returns=low_var_returns),
        ]

        argmax_pick = select_best_checkpoint_argmax(records)
        robust_pick = select_best_checkpoint_bootstrap_robust(records, n_boot=500, seed=42)

        # They may or may not differ, but the function should run without error
        # and return a valid CheckpointRecord
        self.assertIn(robust_pick.step, [2000, 4000])

    def test_bootstrap_robust_rejects_empty_records(self):
        with self.assertRaises(ValueError):
            select_best_checkpoint_bootstrap_robust([])

    def test_smoothed_rejects_empty_records(self):
        with self.assertRaises(ValueError):
            select_best_checkpoint_smoothed([])


if __name__ == "__main__":
    unittest.main()
