"""Behavioural tests for the risk-aware drawdown-penalty reward.

The risk-aware experiment adds one term to the RL reward:

    reward = net_return - lambda * turnover - alpha * drawdown

where ``drawdown`` is the peak-to-current fractional decline of the portfolio
equity curve measured strictly from information available at the current date
(no future data).  These tests pin down causality, exact magnitudes, and that
capital accounting / costs / constraints are untouched by ``alpha``.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from env import PortfolioEnv, PortfolioEnvConfig  # noqa: E402


def make_env(
    log_returns: np.ndarray,
    cost: float = 5e-4,
    episode_length: int = 4,
    turnover_lambda: float = 0.05,
    drawdown_alpha: float = 0.0,
) -> PortfolioEnv:
    """Build a small deterministic two-stock environment."""
    rows = len(log_returns)
    latents = np.column_stack((np.arange(rows, dtype=np.float32), np.ones(rows, dtype=np.float32)))
    return PortfolioEnv(
        latents,
        log_returns,
        train_start=0,
        train_end=rows,
        config=PortfolioEnvConfig(
            episode_length,
            cost,
            turnover_penalty_lambda=turnover_lambda,
            drawdown_penalty_alpha=drawdown_alpha,
        ),
    )


def one_hot(position: int) -> np.ndarray:
    action = np.zeros(3, dtype=np.float32)  # two stocks and cash
    action[position] = 1.0
    return action


def run_episode(environment: PortfolioEnv, actions) -> list[dict]:
    environment.reset(options={"start_index": 0})
    records = []
    for action in actions:
        _, reward, terminated, truncated, info = environment.step(action)
        records.append({"reward": reward, **info})
        if terminated or truncated:
            break
    return records


class DrawdownPenaltyTests(unittest.TestCase):
    def test_zero_alpha_reproduces_baseline_exactly(self):
        """alpha=0 must be numerically identical to the pre-change baseline reward."""
        returns = np.array(
            [[0.0, 0.0], [0.03, -0.02], [-0.01, 0.02], [0.04, 0.01], [0.02, -0.03]]
        )
        actions = [one_hot(0), one_hot(1), one_hot(0), one_hot(2)]
        default_env = make_env(returns, drawdown_alpha=0.0)
        explicit_env = make_env(returns, drawdown_alpha=0.0)
        baseline_records = run_episode(default_env, actions)
        explicit_records = run_episode(explicit_env, actions)
        self.assertEqual(len(baseline_records), len(explicit_records))
        for base, explicit in zip(baseline_records, explicit_records):
            self.assertEqual(base["reward"], explicit["reward"])
            self.assertEqual(base["portfolio_value"], explicit["portfolio_value"])
            self.assertEqual(base["turnover"], explicit["turnover"])
            self.assertEqual(base["transaction_cost"], explicit["transaction_cost"])
            # Exact original formula: net_return - lambda * turnover.
            expected = base["net_return"] - 0.05 * base["turnover"]
            self.assertAlmostEqual(base["reward"], expected, places=15)

    def test_zero_drawdown_has_zero_penalty(self):
        """A never-underwater episode pays no drawdown penalty."""
        returns = np.array(
            [[0.0, 0.0], [0.01, 0.01], [0.01, 0.01], [0.01, 0.01], [0.01, 0.01]]
        )
        actions = [one_hot(0)] * 4
        records = run_episode(make_env(returns, drawdown_alpha=0.1), actions)
        for record in records:
            self.assertAlmostEqual(record["drawdown"], 0.0, places=15)
            self.assertAlmostEqual(record["drawdown_penalty"], 0.0, places=15)
            expected = record["net_return"] - 0.05 * record["turnover"]
            self.assertAlmostEqual(record["reward"], expected, places=15)

    def test_positive_drawdown_incurs_exact_causal_penalty(self):
        """Penalty equals alpha * drawdown of the realised equity curve so far."""
        returns = np.array(
            [[0.0, 0.0], [-0.05, -0.05], [-0.04, -0.04], [0.06, 0.06], [-0.02, -0.02]]
        )
        alpha = 0.25
        actions = [one_hot(0)] * 4
        records = run_episode(make_env(returns, drawdown_alpha=alpha), actions)

        # Independently rebuild the causal equity curve / running peak.
        peak = 1.0
        value = 1.0
        self.assertEqual(len(records), 4)
        for step, record in enumerate(records):
            value *= 1.0 + record["net_return"]
            peak = max(peak, value)
            expected_dd = max(0.0, (peak - value) / peak)
            self.assertAlmostEqual(record["portfolio_value"], value, places=14)
            self.assertAlmostEqual(record["drawdown"], expected_dd, places=14)
            self.assertAlmostEqual(record["drawdown_penalty"], alpha * expected_dd, places=14)
            expected_reward = (
                record["net_return"] - 0.05 * record["turnover"] - alpha * expected_dd
            )
            self.assertAlmostEqual(record["reward"], expected_reward, places=14)
        # Sanity: the scenario actually goes underwater and recovery shrinks DD.
        self.assertGreater(records[1]["drawdown"], 0.0)
        self.assertLess(records[2]["drawdown"], records[1]["drawdown"])

    def test_reward_uses_only_current_and_past_information(self):
        """Changing FUTURE returns cannot alter past rewards or drawdowns."""
        shared_prefix = np.array([[0.0, 0.0], [-0.03, -0.03], [-0.02, 0.01]])
        future_a = np.array([[0.05, 0.05], [0.04, -0.01]])
        future_b = np.array([[-0.06, 0.02], [-0.05, -0.05]])
        returns_a = np.vstack((shared_prefix, future_a))
        returns_b = np.vstack((shared_prefix, future_b))
        actions = [one_hot(0), one_hot(1), one_hot(0), one_hot(2)]
        records_a = run_episode(make_env(returns_a, drawdown_alpha=0.2), actions)
        records_b = run_episode(make_env(returns_b, drawdown_alpha=0.2), actions)
        n_shared = len(shared_prefix) - 1  # steps whose returns are identical
        for step in range(n_shared):
            self.assertEqual(records_a[step]["reward"], records_b[step]["reward"])
            self.assertEqual(records_a[step]["drawdown"], records_b[step]["drawdown"])
            self.assertEqual(records_a[step]["portfolio_value"], records_b[step]["portfolio_value"])

    def test_capital_accounting_costs_and_weights_unaffected_by_alpha(self):
        """alpha changes only the reward signal, never wealth/costs/actions."""
        returns = np.array(
            [[0.0, 0.0], [-0.04, 0.02], [0.03, -0.03], [-0.01, -0.01], [0.05, 0.02]]
        )
        actions = [one_hot(0), one_hot(1), one_hot(0), one_hot(1)]
        cheap = run_episode(make_env(returns, drawdown_alpha=0.0), actions)
        costly = run_episode(make_env(returns, drawdown_alpha=7.0), actions)
        for base, risky in zip(cheap, costly):
            self.assertEqual(base["transaction_cost"], risky["transaction_cost"])
            self.assertEqual(base["turnover"], risky["turnover"])
            self.assertEqual(base["portfolio_value"], risky["portfolio_value"])
            self.assertEqual(base["gross_return"], risky["gross_return"])
            self.assertTrue(np.array_equal(base["target_weights"], risky["target_weights"]))
            # Reward difference is exactly alpha * drawdown.
            self.assertAlmostEqual(
                base["reward"] - risky["reward"],
                7.0 * risky["drawdown"],
                places=14,
            )

    def test_simplex_constraints_unchanged_under_penalty(self):
        """Actions are still projected onto the long-only simplex when alpha > 0."""
        returns = np.array([[0.0, 0.0], [-0.02, 0.03], [0.01, -0.01], [0.02, 0.02], [0.0, 0.0]])
        environment = make_env(returns, drawdown_alpha=0.5)
        environment.reset(options={"start_index": 0})
        for raw in (np.array([10.0, -5.0, 3.0]), np.array([-1.0, -1.0, -1.0]), np.array([0.5, 0.5, 0.5])):
            _, _, _, _, info = environment.step(raw.astype(np.float32))
            weights = info["target_weights"]
            self.assertAlmostEqual(weights.sum(), 1.0, places=12)
            self.assertTrue((weights >= 0.0).all())

    def test_penalty_scales_linearly_in_alpha(self):
        returns = np.array([[0.0, 0.0], [-0.05, 0.0], [-0.03, 0.01], [0.02, 0.02], [-0.01, 0.0]])
        actions = [one_hot(0), one_hot(1), one_hot(0), one_hot(2)]
        low = run_episode(make_env(returns, drawdown_alpha=0.1), actions)
        high = run_episode(make_env(returns, drawdown_alpha=0.2), actions)
        for lo, hi in zip(low, high):
            self.assertAlmostEqual(lo["reward"] - hi["reward"], 0.1 * lo["drawdown"], places=14)

    def test_negative_alpha_rejected(self):
        returns = np.zeros((5, 2))
        with self.assertRaises(ValueError):
            make_env(returns, drawdown_alpha=-0.1)

    def test_drawdown_resets_between_episodes(self):
        """Peak and value reset each episode, so penalties restart from zero."""
        returns = np.array([[0.0, 0.0], [-0.05, -0.05], [-0.05, -0.05], [0.0, 0.0], [0.0, 0.0]])
        environment = make_env(returns, drawdown_alpha=0.3)
        actions = [one_hot(0), one_hot(0), one_hot(2)]
        first = run_episode(environment, actions)
        second = run_episode(environment, actions)
        self.assertAlmostEqual(first[1]["drawdown"], second[1]["drawdown"], places=14)
        self.assertAlmostEqual(first[1]["reward"], second[1]["reward"], places=14)


if __name__ == "__main__":
    unittest.main()
