"""Train and diagnose a PPO policy over the frozen Stage 2 market states.

The Stage 2 encoder is frozen by construction: this module loads its persisted
``latent_states.parquet`` output through :mod:`env`, and PPO receives only
those fixed vectors plus portfolio weights.  It never creates encoder
parameters or includes them in an optimiser.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env import EnvironmentData, PortfolioEnv, PortfolioEnvConfig, load_environment_data, make_environment


TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class PPOConfig:
    """PPO and evaluation settings selected for the small daily-data environment."""

    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 64
    total_timesteps: int = 20_000
    evaluation_frequency: int = 2_000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coefficient: float = 0.01
    seed: int = 17


@dataclass(frozen=True)
class ValidationRollout:
    """All step-level values needed to calculate validation policy diagnostics."""

    dates: tuple[str | None, ...]
    rewards: np.ndarray
    turnovers: np.ndarray
    target_weights: np.ndarray

    @property
    def cumulative_return(self) -> float:
        return float(np.prod(1.0 + self.rewards) - 1.0)

    @property
    def sharpe_ratio(self) -> float:
        return annualized_sharpe(self.rewards)

    @property
    def mean_turnover(self) -> float:
        return float(np.mean(self.turnovers))


class PolicyLike(Protocol):
    """The subset of the stable-baselines policy interface needed for evaluation."""

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, Any]: ...


class CashPolicy:
    """A deterministic zero-risk baseline that always chooses the cash vertex."""

    def __init__(self, asset_count: int) -> None:
        self.action = np.zeros(asset_count, dtype=np.float32)
        self.action[-1] = 1.0

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return self.action.copy(), None


def set_seed(seed: int) -> None:
    """Set local training seeds in addition to PPO's own environment seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_bounds(index: pd.DatetimeIndex, cutoffs_path: Path) -> dict[str, tuple[int, int]]:
    """Resolve persisted chronological split dates into validated half-open intervals."""
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    bounds: dict[str, tuple[int, int]] = {}
    for name in ("train", "validation", "test"):
        try:
            start_date = pd.Timestamp(cutoffs[name]["start"])
            end_date = pd.Timestamp(cutoffs[name]["end"])
        except KeyError as error:
            raise ValueError(f"split_cutoffs.json is missing {name!r} start/end dates.") from error
        if start_date not in index or end_date not in index:
            raise ValueError(f"{name} split dates are not present in the data index.")
        bounds[name] = (int(index.get_loc(start_date)), int(index.get_loc(end_date)) + 1)
    train, validation, test = bounds["train"], bounds["validation"], bounds["test"]
    if not (train[0] == 0 and train[1] == validation[0] and validation[1] == test[0] and test[1] == len(index)):
        raise ValueError("Train/validation/test cutoffs must partition the full chronological index.")
    return bounds


def make_full_validation_environment(data: EnvironmentData, validation_bounds: tuple[int, int]) -> PortfolioEnv:
    """Create one deterministic rollout that earns every validation-day return.

    The initial observation is the final train latent state; its first action
    earns the first validation return.  This uses only information available
    before that validation day and includes no test rows.
    """
    validation_start, validation_end = validation_bounds
    if validation_start == 0:
        raise ValueError("Validation rollout requires one preceding observation date.")
    episode_length = validation_end - validation_start
    return PortfolioEnv(
        data.latent_states,
        data.log_returns,
        train_start=validation_start - 1,
        train_end=validation_end,
        config=PortfolioEnvConfig(episode_length=episode_length, transaction_cost_rate=5e-4),
        dates=data.dates,
    )


def annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Compute annualized Sharpe with a zero convention for the all-cash baseline."""
    values = np.asarray(daily_returns, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Sharpe requires at least two finite daily returns.")
    standard_deviation = float(values.std(ddof=1))
    if standard_deviation < 1e-12:
        # All-cash has exactly zero return/variance.  Reporting zero keeps the
        # comparison explicit rather than silently presenting an infinite/NaN metric.
        return 0.0
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * values.mean() / standard_deviation)


def rollout_policy(policy: PolicyLike, environment: PortfolioEnv, start_index: int) -> ValidationRollout:
    """Roll a deterministic policy across a fixed interval and retain trade diagnostics."""
    observation, _ = environment.reset(options={"start_index": start_index})
    dates: list[str | None] = []
    rewards: list[float] = []
    turnovers: list[float] = []
    weights: list[np.ndarray] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = policy.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = environment.step(action)
        dates.append(info["date"])
        # Record actual net_return (not the shaped reward) so validation Sharpe
        # reflects true capital performance regardless of turnover_penalty_lambda.
        rewards.append(float(info["net_return"]))
        turnovers.append(float(info["turnover"]))
        weights.append(np.asarray(info["target_weights"], dtype=np.float64))
    if not rewards:
        raise RuntimeError("Validation rollout produced no steps.")
    return ValidationRollout(tuple(dates), np.asarray(rewards), np.asarray(turnovers), np.vstack(weights))


def diagnose_degeneracy(policy_rollout: ValidationRollout, cash_rollout: ValidationRollout) -> dict[str, Any]:
    """Make the requested cash, turnover, and Sharpe comparisons explicit."""
    non_cash_exposure = policy_rollout.target_weights[:, :-1].sum(axis=1)
    ever_away_from_cash = bool(np.any(non_cash_exposure > 1e-3))
    turnover = policy_rollout.turnovers
    turnover_distribution = {
        "min": float(np.min(turnover)),
        "median": float(np.median(turnover)),
        "mean": float(np.mean(turnover)),
        "p95": float(np.quantile(turnover, 0.95)),
        "max": float(np.max(turnover)),
        "near_zero_share": float(np.mean(turnover < 1e-4)),
        "high_turnover_share": float(np.mean(turnover > 0.5)),
    }
    policy_sharpe, cash_sharpe = policy_rollout.sharpe_ratio, cash_rollout.sharpe_ratio
    concerns: list[str] = []
    if not ever_away_from_cash:
        concerns.append("The policy never materially allocated away from cash.")
    if turnover_distribution["high_turnover_share"] > 0.95:
        concerns.append("Turnover exceeded 0.5 on more than 95% of validation steps (thrashing).")
    if turnover_distribution["near_zero_share"] > 0.95 and not ever_away_from_cash:
        concerns.append("Turnover was near zero throughout because the policy remained in cash (frozen).")
    if policy_sharpe <= cash_sharpe:
        concerns.append("Validation Sharpe did not beat the all-cash baseline.")
    return {
        "ever_allocated_away_from_cash": ever_away_from_cash,
        "mean_non_cash_exposure": float(np.mean(non_cash_exposure)),
        "turnover_distribution": turnover_distribution,
        "validation_sharpe": policy_sharpe,
        "all_cash_sharpe": cash_sharpe,
        "sharpe_beats_all_cash": bool(policy_sharpe > cash_sharpe),
        "assessment": "concerning" if concerns else "healthy",
        "concerns": concerns,
    }


class ValidationMetricsCallback(BaseCallback):
    """Evaluate and save the exact PPO model at every validation interval."""

    def __init__(
        self,
        validation_environment: PortfolioEnv,
        validation_start_index: int,
        evaluation_frequency: int,
        checkpoint_directory: Path,
        checkpoint_prefix: str = "ppo_frozen_latent",
    ) -> None:
        super().__init__()
        if evaluation_frequency < 1:
            raise ValueError("evaluation_frequency must be positive.")
        if not checkpoint_prefix:
            raise ValueError("checkpoint_prefix must be non-empty.")
        self.validation_environment = validation_environment
        self.validation_start_index = validation_start_index
        self.evaluation_frequency = evaluation_frequency
        self.checkpoint_directory = checkpoint_directory
        self.checkpoint_prefix = checkpoint_prefix
        self.records: list[dict[str, float | int | str]] = []

    def _checkpoint_path(self, timesteps: int) -> Path:
        """Return the extension-free SB3 path for one evaluated policy."""
        return self.checkpoint_directory / f"{self.checkpoint_prefix}_{timesteps}_steps"

    def _on_step(self) -> bool:
        if self.num_timesteps % self.evaluation_frequency != 0:
            return True
        self.record_evaluation(int(self.num_timesteps))
        return True

    def record_evaluation(self, timesteps: int) -> None:
        """Evaluate and save the current parameters as one atomic audit record."""
        validation = rollout_policy(self.model, self.validation_environment, self.validation_start_index)
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self._checkpoint_path(timesteps)
        self.model.save(str(checkpoint_path))
        saved_checkpoint_path = checkpoint_path.with_suffix(".zip")
        if not saved_checkpoint_path.is_file():
            raise RuntimeError(f"PPO did not create evaluation checkpoint {saved_checkpoint_path}.")
        episode_rewards = [float(item["r"]) for item in self.model.ep_info_buffer]
        mean_episode_reward = float(np.mean(episode_rewards)) if episode_rewards else float("nan")
        self.records.append(
            {
                "timesteps": timesteps,
                "checkpoint_path": str(saved_checkpoint_path),
                "mean_episode_reward": mean_episode_reward,
                "validation_sharpe": validation.sharpe_ratio,
                "mean_validation_turnover": validation.mean_turnover,
            }
        )
        print(
            f"timesteps={timesteps} mean_episode_reward={mean_episode_reward:.6f} "
            f"validation_sharpe={validation.sharpe_ratio:.4f} mean_turnover={validation.mean_turnover:.6f} "
            f"checkpoint={saved_checkpoint_path}"
        )


def select_best_checkpoint(training_log: pd.DataFrame) -> pd.Series:
    """Select the earliest checkpoint attaining the maximum finite validation Sharpe.

    Selecting from the persisted evaluation records ensures the saved final
    policy is the policy that was actually measured, rather than a later PPO
    update whose validation performance may have deteriorated.
    """
    required_columns = {"timesteps", "checkpoint_path", "validation_sharpe"}
    if training_log.empty or not required_columns.issubset(training_log.columns):
        raise ValueError("Training log is empty or missing checkpoint-selection columns.")
    candidates = training_log.loc[np.isfinite(training_log["validation_sharpe"].to_numpy(dtype=np.float64))].copy()
    if candidates.empty:
        raise ValueError("Training log has no finite validation Sharpe values to select from.")
    candidates["timesteps"] = pd.to_numeric(candidates["timesteps"], errors="raise")
    candidates = candidates.sort_values(
        ["validation_sharpe", "timesteps"], ascending=[False, True], kind="stable"
    )
    selected = candidates.iloc[0]
    if not isinstance(selected["checkpoint_path"], str) or not selected["checkpoint_path"]:
        raise ValueError("Selected evaluation record has no checkpoint path.")
    return selected


def plot_training_metrics(log: pd.DataFrame, figures_directory: Path) -> None:
    """Save the three required training-progress figures from the persistent CSV log."""
    import matplotlib.pyplot as plt

    required_columns = {"timesteps", "mean_episode_reward", "validation_sharpe", "mean_validation_turnover"}
    if log.empty or not required_columns.issubset(log.columns):
        raise ValueError("Training log is empty or missing required metric columns.")
    figures_directory.mkdir(parents=True, exist_ok=True)
    specifications = (
        ("mean_episode_reward", "Mean training episode reward", "ppo_episode_reward.png"),
        ("validation_sharpe", "Validation Sharpe ratio", "ppo_validation_sharpe.png"),
        ("mean_validation_turnover", "Mean validation turnover", "ppo_validation_turnover.png"),
    )
    for column, ylabel, filename in specifications:
        figure, axis = plt.subplots(figsize=(7.5, 4.5))
        axis.plot(log["timesteps"], log[column], marker="o")
        axis.set(xlabel="Training timesteps", ylabel=ylabel, title=ylabel + " over PPO training")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(figures_directory / filename, dpi=160)
        plt.close(figure)


def _rollout_frame(rollout: ValidationRollout, tickers: tuple[str, ...]) -> pd.DataFrame:
    columns = [f"weight_{ticker}" for ticker in tickers] + ["weight_cash"]
    frame = pd.DataFrame(rollout.target_weights, columns=columns)
    frame.insert(0, "date", rollout.dates)
    frame["net_return"] = rollout.rewards
    frame["turnover"] = rollout.turnovers
    return frame


def train_policy(
    features_path: Path,
    latent_path: Path,
    cutoffs_path: Path,
    output_directory: Path,
    figures_directory: Path,
    config: PPOConfig,
    turnover_penalty_lambda: float = 0.0,
) -> dict[str, Any]:
    """Train PPO, promote its best validation checkpoint, and audit that policy.

    Parameters
    ----------
    turnover_penalty_lambda:
        Per-unit turnover penalty added to the RL reward signal:
        ``reward = net_return - lambda * turnover``.  Portfolio capital always
        tracks true ``net_return``; only the reward seen by PPO is affected.
        Default 0.0 reproduces the original Stage 4 behaviour.
    """
    if config.total_timesteps < config.evaluation_frequency:
        raise ValueError("total_timesteps must be at least evaluation_frequency for a non-empty training log.")
    if config.n_steps < config.batch_size or config.n_steps % config.batch_size:
        raise ValueError("n_steps must be divisible by batch_size and no smaller than it.")
    if turnover_penalty_lambda < 0:
        raise ValueError("turnover_penalty_lambda must be non-negative.")
    set_seed(config.seed)
    data = load_environment_data(features_path, latent_path, cutoffs_path)
    bounds = split_bounds(data.dates, cutoffs_path)
    if bounds["train"] != (data.train_start, data.train_end):
        raise RuntimeError("Environment train bounds disagree with split_cutoffs.json.")
    env_config = PortfolioEnvConfig(episode_length=250, turnover_penalty_lambda=turnover_penalty_lambda)
    training_environment = Monitor(make_environment(data, env_config))
    training_environment.reset(seed=config.seed)
    validation_environment = make_full_validation_environment(data, bounds["validation"])
    validation_start = bounds["validation"][0] - 1
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_directory = output_directory / "ppo_checkpoints"
    callback = ValidationMetricsCallback(
        validation_environment,
        validation_start,
        config.evaluation_frequency,
        checkpoint_directory,
    )
    model = PPO(
        "MlpPolicy",
        training_environment,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        ent_coef=config.entropy_coefficient,
        seed=config.seed,
        verbose=0,
    )
    model.learn(total_timesteps=config.total_timesteps, callback=callback, progress_bar=False)
    if not callback.records or callback.records[-1]["timesteps"] != model.num_timesteps:
        # PPO collects complete ``n_steps`` rollouts, so a requested total that
        # is not divisible by n_steps can finish slightly above the target.
        # Persist a final evaluation for the exact saved-policy timestep.
        callback.record_evaluation(int(model.num_timesteps))
    if not callback.records:
        raise RuntimeError("PPO training completed without producing an evaluation record.")
    training_log = pd.DataFrame(callback.records)
    selected_record = select_best_checkpoint(training_log)
    selected_checkpoint_path = Path(str(selected_record["checkpoint_path"]))
    if not selected_checkpoint_path.is_file():
        raise RuntimeError(f"Selected checkpoint is missing: {selected_checkpoint_path}")
    selected_timestep = int(selected_record["timesteps"])
    selected_validation_sharpe = float(selected_record["validation_sharpe"])
    training_log["is_selected_checkpoint"] = training_log["checkpoint_path"] == str(selected_checkpoint_path)
    log_path = output_directory / "ppo_training_log.csv"
    training_log.to_csv(log_path, index=False)
    plot_training_metrics(training_log, figures_directory)

    selected_model = PPO.load(str(selected_checkpoint_path))
    model_path = output_directory / "ppo_frozen_latent_policy"
    selected_model.save(str(model_path))
    selection_reason = (
        "Selected the earliest checkpoint with the highest finite validation Sharpe "
        f"({selected_validation_sharpe:.4f}) across {len(training_log)} evaluations."
    )
    print(
        "Selected PPO checkpoint: "
        f"timestep={selected_timestep}, checkpoint={selected_checkpoint_path}, reason={selection_reason}"
    )

    selected_policy = rollout_policy(selected_model, validation_environment, validation_start)
    cash_policy = rollout_policy(CashPolicy(validation_environment.asset_count), validation_environment, validation_start)
    diagnostics = diagnose_degeneracy(selected_policy, cash_policy)
    diagnostics.update(
        {
            "validation_cumulative_return": selected_policy.cumulative_return,
            "all_cash_cumulative_return": cash_policy.cumulative_return,
            "validation_steps": len(selected_policy.rewards),
            "actual_training_timesteps": int(model.num_timesteps),
            "selected_checkpoint_timestep": selected_timestep,
            "selected_checkpoint_path": str(selected_checkpoint_path),
            "selected_validation_sharpe": selected_validation_sharpe,
            "sharpe_excess_vs_all_cash": selected_policy.sharpe_ratio - cash_policy.sharpe_ratio,
            "checkpoint_selection_reason": selection_reason,
            "frozen_encoder_source": str(latent_path),
            "turnover_penalty_lambda": turnover_penalty_lambda,
            "ppo_config": asdict(config),
        }
    )
    diagnostics_path = output_directory / "ppo_validation_diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    _rollout_frame(selected_policy, data.tickers).to_csv(output_directory / "ppo_validation_rollout.csv", index=False)
    return {
        "model_path": str(model_path) + ".zip",
        "log_path": str(log_path),
        "diagnostics_path": str(diagnostics_path),
        "diagnostics": diagnostics,
        "evaluation_count": len(training_log),
        "selected_checkpoint_path": str(selected_checkpoint_path),
        "selected_checkpoint_timestep": selected_timestep,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on frozen Stage 2 latent states.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/market_features.parquet"))
    parser.add_argument("--latents", type=Path, default=Path("data/processed/latent_states.parquet"))
    parser.add_argument("--cutoffs", type=Path, default=Path("data/processed/split_cutoffs.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--total-timesteps", type=int, default=PPOConfig.total_timesteps)
    parser.add_argument("--evaluation-frequency", type=int, default=PPOConfig.evaluation_frequency)
    parser.add_argument("--seed", type=int, default=PPOConfig.seed)
    parser.add_argument(
        "--turnover-penalty", type=float, default=0.0,
        help="Turnover penalty lambda: reward = net_return - lambda * turnover. Default 0.0.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PPOConfig(
        total_timesteps=args.total_timesteps,
        evaluation_frequency=args.evaluation_frequency,
        seed=args.seed,
    )
    result = train_policy(
        args.features, args.latents, args.cutoffs, args.output_dir, args.figures_dir,
        config, turnover_penalty_lambda=args.turnover_penalty,
    )
    diagnostics = result["diagnostics"]
    print(
        "PPO summary: "
        f"evaluations={result['evaluation_count']}, "
        f"selected_timestep={result['selected_checkpoint_timestep']}, "
        f"validation_sharpe={diagnostics['validation_sharpe']:.4f}, "
        f"all_cash_sharpe={diagnostics['all_cash_sharpe']:.4f}, "
        f"assessment={diagnostics['assessment']}"
    )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
