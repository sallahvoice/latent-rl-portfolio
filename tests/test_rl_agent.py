"""Focused correctness tests for PPO validation diagnostics."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl_agent import (  # noqa: E402
    ValidationRollout,
    annualized_sharpe,
    diagnose_degeneracy,
    select_best_checkpoint,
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


if __name__ == "__main__":
    unittest.main()
