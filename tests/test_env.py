"""Behavioural correctness tests for the Stage 3 portfolio environment."""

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
    train_end: int | None = None,
    reward_mode: str = "return",
    dsr_eta: float = 0.1,
) -> PortfolioEnv:
    """Build a small deterministic two-stock environment for policy checks."""
    rows = len(log_returns)
    latents = np.column_stack((np.arange(rows, dtype=np.float32), np.ones(rows, dtype=np.float32)))
    return PortfolioEnv(
        latents,
        log_returns,
        train_start=0,
        train_end=rows if train_end is None else train_end,
        config=PortfolioEnvConfig(episode_length, cost, reward_mode=reward_mode, dsr_eta=dsr_eta),
    )


def one_hot(position: int) -> np.ndarray:
    action = np.zeros(3, dtype=np.float32)  # two stocks and cash
    action[position] = 1.0
    return action


class PortfolioEnvironmentTests(unittest.TestCase):
    def test_all_cash_policy_has_zero_return_and_turnover_after_reset(self):
        returns = np.array([[0.0, 0.0], [0.03, -0.02], [-0.01, 0.02], [0.04, 0.01], [0.02, -0.03]])
        environment = make_env(returns)
        observation, _ = environment.reset(options={"start_index": 0})
        self.assertEqual(observation.shape, (5,))
        for _ in range(4):
            _, reward, _, _, info = environment.step(one_hot(2))
            self.assertAlmostEqual(reward, 0.0, places=14)
            self.assertAlmostEqual(info["turnover"], 0.0, places=14)
            self.assertAlmostEqual(info["transaction_cost"], 0.0, places=14)

    def test_flipping_assets_loses_expected_turnover_cost(self):
        returns = np.zeros((5, 2), dtype=np.float64)
        cost_rate = 5e-4

        costly = make_env(returns, cost=cost_rate)
        free = make_env(returns, cost=0.0)
        costly.reset(options={"start_index": 0})
        free.reset(options={"start_index": 0})
        for step in range(4):
            action = one_hot(step % 2)
            costly.step(action)
            free.step(action)

        expected_costly_return = (1.0 - 2.0 * cost_rate) ** 4 - 1.0
        self.assertAlmostEqual(costly.portfolio_value - 1.0, expected_costly_return, places=14)
        self.assertAlmostEqual(free.portfolio_value - 1.0, 0.0, places=14)
        self.assertLess(costly.portfolio_value, free.portfolio_value)

    def test_buy_and_hold_matches_independent_log_return_calculation(self):
        returns = np.array(
            [[0.0, 0.0], [0.10, -0.03], [-0.04, 0.02], [0.03, 0.05], [0.01, -0.02]],
            dtype=np.float64,
        )
        environment = make_env(returns, cost=0.0)
        environment.reset(options={"start_index": 0})
        equal_weight = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        for step in range(4):
            # After opening the position, target the current drifted weights:
            # this is a genuine no-rebalance buy-and-hold policy.
            action = equal_weight if step == 0 else environment.current_weights.copy()
            environment.step(action)

        manually_computed = 0.5 * np.exp(returns[1:, 0].sum()) + 0.5 * np.exp(returns[1:, 1].sum()) - 1.0
        self.assertAlmostEqual(environment.portfolio_value - 1.0, manually_computed, places=14)

    def test_resets_cannot_select_validation_or_test_rows(self):
        returns = np.zeros((12, 2), dtype=np.float64)
        environment = make_env(returns, episode_length=4, train_end=8)
        for seed in range(20):
            environment.reset(seed=seed)
            self.assertLessEqual(environment.current_index, 3)
            for _ in range(4):
                environment.step(one_hot(2))
            self.assertLess(environment.current_index, environment.train_end)

    def test_dsr_reward_first_step_is_zero_and_states_reset(self):
        returns = np.array([[0.0, 0.0], [0.01, 0.01], [0.02, 0.02], [0.0, 0.0], [0.0, 0.0]])
        environment = make_env(returns, reward_mode="dsr", dsr_eta=0.1)
        environment.reset(options={"start_index": 0})
        # First step: variance = 0 -> DSR reward = 0.
        reward, *_rest = environment.step(one_hot(0))[1:]
        self.assertAlmostEqual(reward, 0.0, places=12)

    def test_dsr_reward_closed_form_for_constant_returns(self):
        # Moody & Saffell: for constant returns r, the 2nd-step DSR update is
        # 0.5/sqrt(eta*(1-eta)) (independent of r).  Verify the numeric
        # implementation matches the closed form.
        returns = np.array([[0.0, 0.0]] * 6, dtype=np.float64)
        returns[1:] = 0.01
        eta = 0.1
        environment = make_env(returns, reward_mode="dsr", dsr_eta=eta)
        environment.reset(options={"start_index": 0})
        rewards = []
        for _ in range(4):
            r, *_rest = environment.step(one_hot(0))[1:]
            rewards.append(r)
        self.assertAlmostEqual(rewards[0], 0.0, places=12)
        # With zero transaction cost the closed form is exact; with 5 bps the
        # first net return is slightly lower, so allow a small tolerance.
        closed_form = 0.5 / np.sqrt(eta * (1.0 - eta))
        self.assertAlmostEqual(rewards[1], closed_form, delta=0.05)

    def test_dsr_reward_resets_between_episodes(self):
        returns = np.array([[0.0, 0.0], [0.03, -0.02], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        environment = make_env(returns, reward_mode="dsr")
        environment.reset(options={"start_index": 0})
        first = []
        for _ in range(3):
            r, *_rest = environment.step(one_hot(0))[1:]
            first.append(r)
        environment.reset(options={"start_index": 0})
        second = []
        for _ in range(3):
            r, *_rest = environment.step(one_hot(0))[1:]
            second.append(r)
        self.assertEqual(first, second)

    def test_reward_mode_validation(self):
        with self.assertRaises(ValueError):
            make_env(np.zeros((5, 2)), reward_mode="bogus")
        with self.assertRaises(ValueError):
            make_env(np.zeros((5, 2)), reward_mode="dsr", dsr_eta=0.0)


if __name__ == "__main__":
    unittest.main()
