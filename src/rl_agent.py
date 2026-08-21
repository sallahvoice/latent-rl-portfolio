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


@dataclass
class CheckpointRecord:
    """Stores validation performance and return trajectory for a single evaluation checkpoint."""

    step: int
    path: str
    val_sharpe: float
    val_returns: np.ndarray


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


class EnsemblePolicy:
    """Wraps N trained PPO policies and averages their action distributions at inference time."""

    def __init__(self, policies: list[Any]) -> None:
        if not policies:
            raise ValueError("EnsemblePolicy requires at least one policy.")
        self.policies = policies

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        actions = []
        for policy in self.policies:
            action, _ = policy.predict(observation, deterministic=deterministic)
            actions.append(action)
        return np.mean(actions, axis=0), None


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
    """Create one deterministic rollout that earns every validation-day return."""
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
        self.checkpoint_records: list[CheckpointRecord] = []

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
        self.checkpoint_records.append(
            CheckpointRecord(
                step=timesteps,
                path=str(saved_checkpoint_path),
                val_sharpe=validation.sharpe_ratio,
                val_returns=validation.rewards.copy(),
            )
        )
        print(
            f"timesteps={timesteps} mean_episode_reward={mean_episode_reward:.6f} "
            f"validation_sharpe={validation.sharpe_ratio:.4f} mean_turnover={validation.mean_turnover:.6f} "
            f"checkpoint={saved_checkpoint_path}"
        )


def select_best_checkpoint_argmax(records: list[CheckpointRecord]) -> CheckpointRecord:
    """Original behavior — kept for reproducibility / --selection-mode argmax."""
    finite_records = [r for r in records if np.isfinite(r.val_sharpe)]
    if not finite_records:
        raise ValueError("No finite validation Sharpe records to select from.")
    return min(finite_records, key=lambda r: (-r.val_sharpe, r.step))


def select_best_checkpoint_smoothed(
    records: list[CheckpointRecord],
    window: int = 3,
) -> CheckpointRecord:
    """Select by trailing moving-average of validation Sharpe across the last `window` points."""
    finite_records = [r for r in records if np.isfinite(r.val_sharpe)]
    if not finite_records:
        raise ValueError("No finite validation Sharpe records to select from.")
    if len(finite_records) < window:
        return select_best_checkpoint_argmax(finite_records)

    smoothed = []
    for i in range(len(finite_records)):
        lo = max(0, i - window + 1)
        avg_sharpe = float(np.mean([r.val_sharpe for r in finite_records[lo : i + 1]]))
        smoothed.append((avg_sharpe, -finite_records[i].step, finite_records[i]))

    return max(smoothed, key=lambda x: (x[0], x[1]))[2]


def select_best_checkpoint_bootstrap_robust(
    records: list[CheckpointRecord],
    n_boot: int = 2000,
    block_size: int = 5,
    seed: int = 0,
) -> CheckpointRecord:
    """Select checkpoint with highest lower bound of 95% moving-block bootstrap validation Sharpe."""
    from statistical_tests import moving_block_bootstrap_sharpe

    finite_records = [r for r in records if np.isfinite(r.val_sharpe)]
    if not finite_records:
        raise ValueError("No finite validation Sharpe records to select from.")

    scored = []
    for r in finite_records:
        boot_dist = moving_block_bootstrap_sharpe(
            r.val_returns, n_boot=n_boot, block_size=block_size, seed=seed
        )
        lower_ci = float(np.percentile(boot_dist, 2.5))
        scored.append((lower_ci, -r.step, r))

    return max(scored, key=lambda x: (x[0], x[1]))[2]


SELECTION_STRATEGIES = {
    "argmax": select_best_checkpoint_argmax,
    "smoothed": select_best_checkpoint_smoothed,
    "bootstrap_robust": select_best_checkpoint_bootstrap_robust,
}


def select_best_checkpoint(training_log: pd.DataFrame | list[CheckpointRecord]) -> pd.Series | CheckpointRecord:
    """Legacy helper for dataframe inputs; supports list[CheckpointRecord] via argmax."""
    if isinstance(training_log, list):
        return select_best_checkpoint_argmax(training_log)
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
    selection_mode: str = "argmax",
    reward_mode: str = "return",
    device: str = "cpu",
    drawdown_penalty_alpha: float = 0.0,
) -> dict[str, Any]:
    """Train PPO, promote its best validation checkpoint, and audit that policy.

    ``device`` selects the PyTorch device for the policy network and inference
    (``"cpu"`` or ``"cuda"``).  The default ``"cpu"`` reproduces the original
    behaviour exactly; pass ``device="cuda"`` for GPU training on Colab.  The
    environment and hyperparameters are unchanged regardless of device.
    """
    if config.total_timesteps < config.evaluation_frequency:
        raise ValueError("total_timesteps must be at least evaluation_frequency for a non-empty training log.")
    if config.n_steps < config.batch_size or config.n_steps % config.batch_size:
        raise ValueError("n_steps must be divisible by batch_size and no smaller than it.")
    if turnover_penalty_lambda < 0:
        raise ValueError("turnover_penalty_lambda must be non-negative.")
    if drawdown_penalty_alpha < 0:
        raise ValueError("drawdown_penalty_alpha must be non-negative.")
    if selection_mode not in SELECTION_STRATEGIES:
        raise ValueError(f"Unknown selection_mode {selection_mode!r}; choose from {list(SELECTION_STRATEGIES.keys())}")

    set_seed(config.seed)
    data = load_environment_data(features_path, latent_path, cutoffs_path)
    bounds = split_bounds(data.dates, cutoffs_path)
    if bounds["train"] != (data.train_start, data.train_end):
        raise RuntimeError("Environment train bounds disagree with split_cutoffs.json.")
    env_config = PortfolioEnvConfig(
        episode_length=250,
        turnover_penalty_lambda=turnover_penalty_lambda,
        reward_mode=reward_mode,
        drawdown_penalty_alpha=drawdown_penalty_alpha,
    )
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
        device=device,
    )
    model.learn(total_timesteps=config.total_timesteps, callback=callback, progress_bar=False)
    if not callback.records or callback.records[-1]["timesteps"] != model.num_timesteps:
        callback.record_evaluation(int(model.num_timesteps))
    if not callback.records:
        raise RuntimeError("PPO training completed without producing an evaluation record.")

    training_log = pd.DataFrame(callback.records)
    select_fn = SELECTION_STRATEGIES[selection_mode]
    selected_ckpt_rec = select_fn(callback.checkpoint_records)
    selected_checkpoint_path = Path(selected_ckpt_rec.path)
    if not selected_checkpoint_path.is_file():
        raise RuntimeError(f"Selected checkpoint is missing: {selected_checkpoint_path}")
    selected_timestep = selected_ckpt_rec.step
    selected_validation_sharpe = float(selected_ckpt_rec.val_sharpe)

    training_log["is_selected_checkpoint"] = training_log["checkpoint_path"] == str(selected_checkpoint_path)
    log_path = output_directory / "ppo_training_log.csv"
    training_log.to_csv(log_path, index=False)
    plot_training_metrics(training_log, figures_directory)

    selected_model = PPO.load(str(selected_checkpoint_path), device=device)
    model_path = output_directory / "ppo_frozen_latent_policy"
    selected_model.save(str(model_path))
    selection_reason = (
        f"Selected checkpoint using strategy '{selection_mode}' at timestep {selected_timestep} "
        f"(validation Sharpe={selected_validation_sharpe:.4f}) across {len(training_log)} evaluations."
    )
    print(f"Selected PPO checkpoint: timestep={selected_timestep}, checkpoint={selected_checkpoint_path}, reason={selection_reason}")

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
            "selection_mode": selection_mode,
            "sharpe_excess_vs_all_cash": selected_policy.sharpe_ratio - cash_policy.sharpe_ratio,
            "checkpoint_selection_reason": selection_reason,
            "frozen_encoder_source": str(latent_path),
            "turnover_penalty_lambda": turnover_penalty_lambda,
            "drawdown_penalty_alpha": drawdown_penalty_alpha,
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
        "selection_mode": selection_mode,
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
    parser.add_argument(
        "--drawdown-alpha", type=float, default=0.0,
        help=(
            "Drawdown penalty alpha: reward = net_return - lambda*turnover "
            "- alpha*drawdown (causal, from the running equity peak). Default 0.0."
        ),
    )
    parser.add_argument(
        "--selection-mode", choices=["argmax", "smoothed", "bootstrap_robust"], default="argmax",
        help="Checkpoint selection strategy. 'argmax' reproduces current behavior.",
    )
    parser.add_argument(
        "--reward-mode", choices=["return", "dsr"], default="return",
        help="Policy-gradient reward: 'return' (net_return - λ*turnover) or 'dsr' (Moody & Saffell differential Sharpe).",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="PyTorch device for PPO training (default: cpu; use 'cuda' on Colab GPU).",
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
        selection_mode=args.selection_mode, reward_mode=args.reward_mode,
        device=args.device, drawdown_penalty_alpha=args.drawdown_alpha,
    )
    diagnostics = result["diagnostics"]
    print(
        "PPO summary: "
        f"evaluations={result['evaluation_count']}, "
        f"selected_timestep={result['selected_checkpoint_timestep']}, "
        f"selection_mode={result['selection_mode']}, "
        f"validation_sharpe={diagnostics['validation_sharpe']:.4f}, "
        f"all_cash_sharpe={diagnostics['all_cash_sharpe']:.4f}, "
        f"assessment={diagnostics['assessment']}"
    )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
