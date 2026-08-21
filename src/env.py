"""Gymnasium portfolio environment driven by frozen latent market states.

Latent states are observations only.  Portfolio PnL is always calculated from
the per-ticker log returns engineered by the Stage 1 data pipeline.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


@dataclass(frozen=True)
class EnvironmentData:
    """Aligned latent observations, return series, and chronological split bounds."""

    latent_states: np.ndarray
    log_returns: np.ndarray
    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    train_start: int
    train_end: int


@dataclass(frozen=True)
class PortfolioEnvConfig:
    """Trading assumptions and episode duration for ``PortfolioEnv``."""

    episode_length: int = 250
    transaction_cost_rate: float = 5e-4
    turnover_penalty_lambda: float = 0.0
    """Additional reward penalty per unit of turnover (L1 weight change).

    The RL reward at each step is:

        reward = gross_return - transaction_cost - λ * turnover

    where ``transaction_cost = transaction_cost_rate * turnover``.  Portfolio
    value (capital accounting) always uses ``gross_return - transaction_cost``
    so that λ affects only the *reward signal* seen by the agent, not the
    actual wealth trajectory.  Set λ=0 (default) to recover the original
    behaviour exactly.
    """
    risk_aware_obs: bool = False
    """Append the current episode drawdown as an extra observation dimension.

    When True the observation vector is extended by one scalar:

        obs = [z_t (24) | current_weights (n_assets) | drawdown (1)]

    where ``drawdown`` is the peak-to-current fractional decline in portfolio
    value since episode start (a value in [0, 1], with 0 meaning at or above
    peak).  The encoder is not modified; this augmentation gives the agent
    explicit awareness of its current loss from peak without changing the
    latent market state representation.

    Capital accounting is never affected by this flag.
    """
    drawdown_penalty_alpha: float = 0.0
    """Risk-aware reward penalty per unit of current portfolio drawdown.

    The RL reward at each step becomes:

        reward = net_return - λ * turnover - α * drawdown

    where ``drawdown`` is the peak-to-current fractional decline of the
    portfolio equity curve measured *after* the step's return is realised
    (i.e. from the running peak through the current date only — strictly
    causal, no future information).  Portfolio value accounting always uses
    ``net_return`` alone so α affects only the *reward signal*, never actual
    wealth.  Set α=0 (default) to recover the original behaviour exactly.
    """
    reward_mode: str = "return"
    """Reward signal seen by the agent.

    - ``"return"`` (default): ``net_return - λ * turnover`` as before.
    - ``"dsr"``: Moody & Saffell (1998) Differential Sharpe Ratio of the net
      returns, minus ``λ * turnover``.  Portfolio value accounting is always
      unchanged; only the policy-gradient reward differs.
    """
    dsr_eta: float = 0.1
    """Exponential-decay adaptation rate for the Differential Sharpe Ratio
    (Moody & Saffell 1998).  A higher value tracks recent returns more quickly."""


def _return_columns(features: pd.DataFrame) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return Stage 1 log-return columns and their tickers in dataframe order."""
    columns = tuple(column for column in features.columns if column.endswith("__log_return"))
    if not columns:
        raise ValueError("market_features.parquet contains no '*__log_return' columns.")
    tickers = tuple(column.split("__", maxsplit=1)[0] for column in columns)
    if len(set(tickers)) != len(tickers):
        raise ValueError("Log-return columns contain duplicate ticker symbols.")
    return columns, tickers


def _train_bounds(index: pd.DatetimeIndex, cutoffs_path: Path) -> tuple[int, int]:
    """Read the persisted, inclusive train cutoff as a half-open positional interval."""
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    try:
        start_date = pd.Timestamp(cutoffs["train"]["start"])
        end_date = pd.Timestamp(cutoffs["train"]["end"])
    except KeyError as error:
        raise ValueError("split_cutoffs.json is missing train start/end dates.") from error
    if start_date not in index or end_date not in index:
        raise ValueError("Train cutoff dates are not present in the aligned data index.")
    start, end = int(index.get_loc(start_date)), int(index.get_loc(end_date)) + 1
    if start != 0 or end <= start:
        raise ValueError("The train split must be a non-empty prefix of the chronological data.")
    return start, end


def load_environment_data(
    features_path: Path = Path("data/processed/market_features.parquet"),
    latent_path: Path = Path("data/processed/latent_states.parquet"),
    cutoffs_path: Path = Path("data/processed/split_cutoffs.json"),
) -> EnvironmentData:
    """Load and strictly validate the Stage 1 returns and Stage 2 latent observations."""
    features = pd.read_parquet(features_path)
    latent_frame = pd.read_parquet(latent_path)
    if not isinstance(features.index, pd.DatetimeIndex) or not isinstance(latent_frame.index, pd.DatetimeIndex):
        raise TypeError("Features and latent states must both use DatetimeIndex rows.")
    if not features.index.equals(latent_frame.index):
        raise ValueError("Latent-state dates do not exactly align with market-feature dates.")
    if not features.index.is_monotonic_increasing or not features.index.is_unique:
        raise ValueError("Market dates must be unique and chronological.")
    return_columns, tickers = _return_columns(features)
    latent_states = latent_frame.to_numpy(dtype=np.float32)
    log_returns = features.loc[:, return_columns].to_numpy(dtype=np.float64)
    if latent_states.ndim != 2 or latent_states.shape[1] == 0:
        raise ValueError("Latent states must be a non-empty two-dimensional matrix.")
    if not np.isfinite(latent_states).all() or not np.isfinite(log_returns).all():
        raise ValueError("Latent states or per-ticker log returns contain NaN or infinity.")
    train_start, train_end = _train_bounds(features.index, cutoffs_path)
    return EnvironmentData(latent_states, log_returns, features.index, tickers, train_start, train_end)


def project_to_simplex(raw_weights: np.ndarray) -> np.ndarray:
    """Project a finite vector onto the non-negative simplex that sums to one."""
    values = np.asarray(raw_weights, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("An action must be a non-empty one-dimensional vector.")
    if not np.isfinite(values).all():
        raise ValueError("An action contains NaN or infinity.")
    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    candidates = ordered - cumulative / np.arange(1, len(values) + 1) > 0
    if not candidates.any():  # mathematically unreachable for finite vectors
        raise RuntimeError("Simplex projection could not identify an active coordinate.")
    rho = np.flatnonzero(candidates)[-1]
    threshold = cumulative[rho] / (rho + 1)
    projected = np.maximum(values - threshold, 0.0)
    # Explicitly normalise only for floating-point roundoff, never as a repair
    # for invalid input.
    projected /= projected.sum()
    return projected.astype(np.float64, copy=False)


class PortfolioEnv(gym.Env[np.ndarray, np.ndarray]):
    """A train-only continuous-action portfolio allocation environment.

    At observation date ``t``, the agent selects target weights.  They are
    traded from the current post-return allocation, charged proportional L1
    turnover, then exposed to the market return observed at ``t + 1``.  The
    next observation uses ``z_(t+1)`` and the resulting drifted weights.

    TODO: Stage 4 may add a rolling-volatility reward penalty after baseline
    PPO behaviour is established.  This environment intentionally uses plain
    net daily return so the reward remains directly auditable.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        latent_states: np.ndarray,
        log_returns: np.ndarray,
        train_start: int,
        train_end: int,
        config: PortfolioEnvConfig = PortfolioEnvConfig(),
        dates: pd.DatetimeIndex | None = None,
    ) -> None:
        super().__init__()
        self.latent_states = np.asarray(latent_states, dtype=np.float32)
        self.log_returns = np.asarray(log_returns, dtype=np.float64)
        if self.latent_states.ndim != 2 or self.log_returns.ndim != 2:
            raise ValueError("latent_states and log_returns must both be two-dimensional.")
        if len(self.latent_states) != len(self.log_returns):
            raise ValueError("latent_states and log_returns must have identical date rows.")
        if not np.isfinite(self.latent_states).all() or not np.isfinite(self.log_returns).all():
            raise ValueError("Environment inputs contain NaN or infinity.")
        if config.episode_length < 1:
            raise ValueError("episode_length must be positive.")
        if not 0 <= config.transaction_cost_rate <= 0.01:
            raise ValueError("transaction_cost_rate must be between 0 and 1% per unit turnover.")
        if config.turnover_penalty_lambda < 0:
            raise ValueError("turnover_penalty_lambda must be non-negative.")
        if config.drawdown_penalty_alpha < 0:
            raise ValueError("drawdown_penalty_alpha must be non-negative.")
        if config.reward_mode not in ("return", "dsr"):
            raise ValueError("reward_mode must be 'return' or 'dsr'.")
        if config.dsr_eta <= 0 or config.dsr_eta > 1:
            raise ValueError("dsr_eta must be in (0, 1].")
        if not (0 <= train_start < train_end <= len(self.latent_states)):
            raise ValueError("Train bounds must be a non-empty interval within the data.")
        if train_end - train_start <= config.episode_length:
            raise ValueError("Train split is too short for the requested episode length and next-day return.")
        if dates is not None and (not dates.is_monotonic_increasing or len(dates) != len(self.latent_states)):
            raise ValueError("dates must be chronological and aligned with the environment rows.")

        self.config = config
        self.train_start = train_start
        self.train_end = train_end
        self.dates = dates
        self.asset_count = self.log_returns.shape[1] + 1  # final asset is cash
        self.max_start_index = train_end - config.episode_length - 1
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.asset_count,), dtype=np.float32)
        latent_low = self.latent_states.min(axis=0) - np.finfo(np.float32).eps
        latent_high = self.latent_states.max(axis=0) + np.finfo(np.float32).eps
        if config.risk_aware_obs:
            # Drawdown is a single scalar in [0, 1].
            obs_low = np.concatenate((latent_low, np.zeros(self.asset_count + 1, dtype=np.float32)))
            obs_high = np.concatenate((latent_high, np.ones(self.asset_count + 1, dtype=np.float32)))
        else:
            obs_low = np.concatenate((latent_low, np.zeros(self.asset_count, dtype=np.float32)))
            obs_high = np.concatenate((latent_high, np.ones(self.asset_count, dtype=np.float32)))
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        self.current_index: int | None = None
        self.steps_elapsed = 0
        self.current_weights = self._cash_weights()
        self.portfolio_value = 1.0
        self._portfolio_peak = 1.0  # tracks running peak for drawdown obs
        # DSR (Moody & Saffell 1998) recursive statistics.
        self._dsr_A = 0.0  # EMA of returns
        self._dsr_B = 0.0  # EMA of squared returns

    def _cash_weights(self) -> np.ndarray:
        weights = np.zeros(self.asset_count, dtype=np.float64)
        weights[-1] = 1.0
        return weights

    def _dsr_reward(self, net_return: float) -> float:
        """Differential Sharpe Ratio of a single net return (Moody & Saffell 1998).

        Maintains recursive EMA statistics ``A`` (returns) and ``B`` (squared
        returns) and returns the differential update to the Sharpe ratio:

            DSR_t = (B_{t-1} ΔA_t - ½ A_{t-1} ΔB_t) / (B_{t-1} − A_{t-1}²)^{3/2}

        with ``ΔA_t = r_t − A_{t-1}`` and ``ΔB_t = r_t² − B_{t-1}``.  On the
        first step the denominator is zero and the reward is 0.
        """
        eta = self.config.dsr_eta
        A_prev, B_prev = self._dsr_A, self._dsr_B
        delta_A = net_return - A_prev
        delta_B = net_return * net_return - B_prev
        variance = B_prev - A_prev * A_prev
        if variance <= 0.0:
            reward = 0.0
        else:
            reward = (B_prev * delta_A - 0.5 * A_prev * delta_B) / variance ** 1.5
        # Update recursive EMA statistics for the next step.
        self._dsr_A = A_prev + eta * delta_A
        self._dsr_B = B_prev + eta * delta_B
        return float(reward)

    def _current_drawdown(self) -> float:
        """Peak-to-current fractional equity decline from information through now.

        Uses only the portfolio value realised through the current date and
        the running peak accumulated to that same date — strictly causal.
        """
        if self._portfolio_peak <= 0.0:
            raise FloatingPointError("Portfolio peak fell to zero; drawdown is undefined.")
        return float(max(0.0, (self._portfolio_peak - self.portfolio_value) / self._portfolio_peak))

    def _observation(self) -> np.ndarray:
        if self.current_index is None:
            raise RuntimeError("Call reset() before requesting an observation.")
        base = np.concatenate((self.latent_states[self.current_index], self.current_weights)).astype(np.float32)
        if not self.config.risk_aware_obs:
            return base
        # Compute current drawdown from episode peak: in [0, 1].
        drawdown = self._current_drawdown()
        return np.append(base, np.float32(drawdown))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start at a supplied feasible train index or a random train-only index."""
        super().reset(seed=seed)
        requested_start = None if options is None else options.get("start_index")
        if requested_start is None:
            start_index = int(self.np_random.integers(self.train_start, self.max_start_index + 1))
        else:
            start_index = int(requested_start)
            if not self.train_start <= start_index <= self.max_start_index:
                raise ValueError(
                    f"start_index must be in [{self.train_start}, {self.max_start_index}] to remain in train data."
                )
        self.current_index = start_index
        self.steps_elapsed = 0
        self.current_weights = self._cash_weights()
        self.portfolio_value = 1.0
        self._portfolio_peak = 1.0  # reset at start of every episode
        self._dsr_A = 0.0
        self._dsr_B = 0.0
        return self._observation(), {"start_index": start_index, "start_date": self._date_at(start_index)}

    def _date_at(self, position: int) -> str | None:
        return None if self.dates is None else self.dates[position].date().isoformat()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Trade target weights, apply the next day's realised return, and advance one date."""
        if self.current_index is None:
            raise RuntimeError("Call reset() before step().")
        if self.steps_elapsed >= self.config.episode_length:
            raise RuntimeError("Episode has terminated; call reset() before step().")
        raw_action = np.asarray(action, dtype=np.float64)
        if raw_action.shape != (self.asset_count,):
            raise ValueError(f"Action shape must be {(self.asset_count,)}, received {raw_action.shape}.")
        target_weights = project_to_simplex(raw_action)
        turnover = float(np.abs(target_weights - self.current_weights).sum())
        transaction_cost = self.config.transaction_cost_rate * turnover
        return_index = self.current_index + 1
        simple_returns = np.expm1(self.log_returns[return_index])
        gross_return = float(np.dot(target_weights[:-1], simple_returns))
        net_return = gross_return - transaction_cost
        if net_return <= -1.0:
            raise FloatingPointError("A single net return would deplete the portfolio; inspect returns/cost settings.")

        asset_growth = np.concatenate((1.0 + simple_returns, np.array([1.0])))
        post_return_weights = target_weights * asset_growth / (1.0 + gross_return)
        if not np.isfinite(post_return_weights).all() or not np.isclose(post_return_weights.sum(), 1.0):
            raise FloatingPointError("Portfolio-weight update produced invalid weights.")
        self.current_weights = post_return_weights
        # Portfolio value always tracks actual capital, not the shaped reward.
        self.portfolio_value *= 1.0 + net_return
        # Update running peak for risk-aware observation.
        if self.portfolio_value > self._portfolio_peak:
            self._portfolio_peak = self.portfolio_value
        self.current_index = return_index
        self.steps_elapsed += 1
        terminated = self.steps_elapsed == self.config.episode_length
        # Drawdown measured after this step's return is realised: uses only the
        # equity curve through the current date (strictly causal).
        current_drawdown = self._current_drawdown()
        # RL reward = net_return (or DSR) minus optional turnover-penalty and
        # drawdown-penalty terms.  lambda=0, alpha=0 (defaults) and
        # reward_mode='return' reproduce the original.
        if self.config.reward_mode == "dsr":
            base_reward = self._dsr_reward(net_return)
        else:
            base_reward = net_return
        rl_reward = (
            base_reward
            - self.config.turnover_penalty_lambda * turnover
            - self.config.drawdown_penalty_alpha * current_drawdown
        )
        info: dict[str, Any] = {
            "date": self._date_at(return_index),
            "gross_return": gross_return,
            "net_return": net_return,
            "rl_reward": rl_reward,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "turnover_penalty": self.config.turnover_penalty_lambda * turnover,
            "drawdown": current_drawdown,
            "drawdown_penalty": self.config.drawdown_penalty_alpha * current_drawdown,
            "target_weights": target_weights.copy(),
            "portfolio_value": self.portfolio_value,
        }
        return self._observation(), rl_reward, terminated, False, info


def make_environment(
    data: EnvironmentData,
    config: PortfolioEnvConfig = PortfolioEnvConfig(),
) -> PortfolioEnv:
    """Construct the production environment from already validated Stage 1/2 data."""
    return PortfolioEnv(
        data.latent_states,
        data.log_returns,
        data.train_start,
        data.train_end,
        config,
        data.dates,
    )


def _one_hot_action(asset_count: int, position: int) -> np.ndarray:
    action = np.zeros(asset_count, dtype=np.float32)
    action[position] = 1.0
    return action


def policy_checks(data: EnvironmentData, episode_length: int = 20) -> dict[str, float]:
    """Run transparent numerical checks used by the CLI summary and tests."""
    if episode_length > data.train_end - data.train_start - 1:
        raise ValueError("Policy-check episode length does not fit in the train split.")
    start = data.train_start
    cash_action = _one_hot_action(len(data.tickers) + 1, len(data.tickers))

    cash_env = make_environment(data, PortfolioEnvConfig(episode_length, transaction_cost_rate=5e-4))
    cash_env.reset(options={"start_index": start})
    cash_rewards, cash_turnovers = [], []
    for _ in range(episode_length):
        _, reward, _, _, info = cash_env.step(cash_action)
        cash_rewards.append(reward)
        cash_turnovers.append(float(info["turnover"]))

    def flip_return(cost_rate: float) -> float:
        env = make_environment(data, PortfolioEnvConfig(episode_length, transaction_cost_rate=cost_rate))
        env.reset(options={"start_index": start})
        for step in range(episode_length):
            action = _one_hot_action(env.asset_count, step % 2)
            _, _, _, _, _ = env.step(action)
        return env.portfolio_value - 1.0

    flip_no_cost = flip_return(0.0)
    flip_with_cost = flip_return(5e-4)

    buy_hold_env = make_environment(data, PortfolioEnvConfig(episode_length, transaction_cost_rate=0.0))
    buy_hold_env.reset(options={"start_index": start})
    equal_weight = np.concatenate((np.full(len(data.tickers), 1.0 / len(data.tickers)), np.array([0.0])))
    initial_weight = equal_weight[:-1].copy()
    for step in range(episode_length):
        action = equal_weight if step == 0 else buy_hold_env.current_weights.copy()
        buy_hold_env.step(action)
    held_growth = np.exp(data.log_returns[start + 1 : start + episode_length + 1].sum(axis=0))
    manual_buy_hold_return = float(np.dot(initial_weight, held_growth) - 1.0)
    environment_buy_hold_return = buy_hold_env.portfolio_value - 1.0
    if not np.isclose(environment_buy_hold_return, manual_buy_hold_return, rtol=1e-10, atol=1e-12):
        raise AssertionError("Buy-and-hold environment return does not match the independent raw-return calculation.")
    if flip_with_cost >= flip_no_cost:
        raise AssertionError("Turnover costs did not reduce the flipping strategy's return.")
    if not (np.allclose(cash_rewards, 0.0) and np.allclose(cash_turnovers, 0.0)):
        raise AssertionError("All-cash policy should have zero return and turnover from an all-cash start.")
    return {
        "cash_cumulative_return": cash_env.portfolio_value - 1.0,
        "cash_max_turnover": float(np.max(cash_turnovers)),
        "flip_return_without_cost": flip_no_cost,
        "flip_return_with_cost": flip_with_cost,
        "buy_hold_environment_return": environment_buy_hold_return,
        "buy_hold_manual_return": manual_buy_hold_return,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the Stage 3 portfolio environment.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/market_features.parquet"))
    parser.add_argument("--latents", type=Path, default=Path("data/processed/latent_states.parquet"))
    parser.add_argument("--cutoffs", type=Path, default=Path("data/processed/split_cutoffs.json"))
    parser.add_argument("--episode-length", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_environment_data(args.features, args.latents, args.cutoffs)
    environment = make_environment(data, PortfolioEnvConfig(args.episode_length))
    checks = policy_checks(data, min(20, args.episode_length))
    print(
        "Environment summary: "
        f"episode length={environment.config.episode_length}, "
        f"action shape={environment.action_space.shape}, "
        f"observation shape={environment.observation_space.shape}"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
