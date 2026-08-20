"""Part C — Risk-aware observation augmentation.

Retrains PPO with lambda=0.05, seed=17, and risk_aware_obs=True.
The observation space is extended by one scalar: current episode drawdown.
No encoder changes.

Outputs:
  data/processed/risk_aware_obs/  — training artifacts
  data/processed/partc_results.json  — test metrics and comparison
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU; GTX 960 (SM 5.2) incompatible

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from env import (
    EnvironmentData,
    PortfolioEnv,
    PortfolioEnvConfig,
    load_environment_data,
    make_environment,
)
from evaluate import annualized_sharpe, compute_all_metrics, max_drawdown
from rl_agent import (
    PPOConfig,
    ValidationMetricsCallback,
    annualized_sharpe,
    make_full_validation_environment,
    rollout_policy,
    select_best_checkpoint,
    set_seed,
    split_bounds,
)

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data/processed/market_features.parquet"
LATENT_PATH = PROJECT_ROOT / "data/processed/latent_states.parquet"
CUTOFFS_PATH = PROJECT_ROOT / "data/processed/split_cutoffs.json"

LAMBDA = 0.05
SEED = 17  # identical to headline run


def make_risk_aware_validation_environment(
    data: EnvironmentData,
    validation_bounds: tuple[int, int],
    lambda_penalty: float,
) -> PortfolioEnv:
    """Create a full-validation-period environment with risk_aware_obs=True."""
    validation_start, validation_end = validation_bounds
    if validation_start == 0:
        raise ValueError("Validation rollout requires one preceding observation date.")
    episode_length = validation_end - validation_start
    return PortfolioEnv(
        data.latent_states,
        data.log_returns,
        train_start=validation_start - 1,
        train_end=validation_end,
        config=PortfolioEnvConfig(
            episode_length=episode_length,
            transaction_cost_rate=5e-4,
            turnover_penalty_lambda=lambda_penalty,
            risk_aware_obs=True,
        ),
        dates=data.dates,
    )


def make_risk_aware_test_environment(
    data: EnvironmentData,
    cutoffs_path: Path,
) -> tuple[PortfolioEnv, int]:
    """Create the 186-step test environment with risk_aware_obs=True."""
    import pandas as pd
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start = pd.Timestamp(cutoffs["test"]["start"])
    test_end = pd.Timestamp(cutoffs["test"]["end"])
    test_start_pos = int(data.dates.get_loc(test_start))
    test_end_pos = int(data.dates.get_loc(test_end))
    n_test = test_end_pos - test_start_pos + 1
    env = PortfolioEnv(
        data.latent_states,
        data.log_returns,
        train_start=test_start_pos - 1,
        train_end=test_end_pos + 1,
        config=PortfolioEnvConfig(
            episode_length=n_test,
            transaction_cost_rate=5e-4,
            risk_aware_obs=True,
        ),
        dates=data.dates,
    )
    start_index = test_start_pos - 1
    return env, start_index


def main() -> None:
    output_dir = PROJECT_ROOT / "data/processed/risk_aware_obs"
    figures_dir = PROJECT_ROOT / "reports/figures/risk_aware_obs"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Part C: risk_aware_obs=True, lambda={LAMBDA}, seed={SEED}")
    print("=" * 60)

    config = PPOConfig(
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        total_timesteps=20_000,
        evaluation_frequency=2_000,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coefficient=0.01,
        seed=SEED,
    )
    set_seed(SEED)

    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    bounds = split_bounds(data.dates, CUTOFFS_PATH)

    # Training environment with risk_aware_obs=True
    env_config = PortfolioEnvConfig(
        episode_length=250,
        turnover_penalty_lambda=LAMBDA,
        transaction_cost_rate=5e-4,
        risk_aware_obs=True,
    )
    training_env = Monitor(
        PortfolioEnv(
            data.latent_states,
            data.log_returns,
            data.train_start,
            data.train_end,
            env_config,
            data.dates,
        )
    )
    training_env.reset(seed=SEED)

    validation_environment = make_risk_aware_validation_environment(
        data, bounds["validation"], LAMBDA
    )
    validation_start = bounds["validation"][0] - 1

    checkpoint_directory = output_dir / "ppo_checkpoints"
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

    callback = ValidationMetricsCallback(
        validation_environment,
        validation_start,
        config.evaluation_frequency,
        checkpoint_directory,
    )

    print(f"Obs shape with risk_aware_obs=True: {training_env.observation_space.shape}")

    model = PPO(
        "MlpPolicy",
        training_env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        ent_coef=config.entropy_coefficient,
        seed=config.seed,
        verbose=0,
        device="cpu",
    )
    model.learn(total_timesteps=config.total_timesteps, callback=callback, progress_bar=False)

    # Final evaluation at last step if not already recorded
    if not callback.records or callback.records[-1]["timesteps"] != model.num_timesteps:
        callback.record_evaluation(int(model.num_timesteps))

    import pandas as pd
    training_log = pd.DataFrame(callback.records)
    selected_record = select_best_checkpoint(training_log)
    selected_ckpt_path = Path(str(selected_record["checkpoint_path"]))
    selected_timestep = int(selected_record["timesteps"])
    selected_val_sharpe = float(selected_record["validation_sharpe"])

    training_log["is_selected_checkpoint"] = (
        training_log["checkpoint_path"] == str(selected_ckpt_path)
    )
    log_path = output_dir / "ppo_training_log.csv"
    training_log.to_csv(log_path, index=False)

    # Save selected policy
    selected_model = PPO.load(str(selected_ckpt_path), device="cpu")
    policy_path = output_dir / "ppo_frozen_latent_policy"
    selected_model.save(str(policy_path))

    print(
        f"\nSelected checkpoint: timestep={selected_timestep}, "
        f"val_sharpe={selected_val_sharpe:.4f}"
    )
    print(f"Training log: {log_path}")

    # Test rollout using the risk-aware test environment
    print("\nRunning test rollout with risk_aware_obs=True...")
    test_env, test_start_idx = make_risk_aware_test_environment(data, CUTOFFS_PATH)

    obs, _ = test_env.reset(options={"start_index": test_start_idx})
    dates_list: list[str | None] = []
    rewards: list[float] = []
    turnovers: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = selected_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        dates_list.append(info["date"])
        rewards.append(float(info["net_return"]))
        turnovers.append(float(info["turnover"]))

    rewards_arr = np.array(rewards)
    test_sharpe = float(np.sqrt(252) * rewards_arr.mean() / rewards_arr.std(ddof=1))
    cum_ret = float(np.prod(1.0 + rewards_arr) - 1.0)

    equity = np.cumprod(1.0 + rewards_arr)
    running_peak = np.maximum.accumulate(equity)
    test_maxdd = float(np.max((running_peak - equity) / running_peak))
    mean_turnover = float(np.mean(turnovers))
    neg_days = int(np.sum(rewards_arr < 0))

    print(f"\nTest results:")
    print(f"  Sharpe:      {test_sharpe:.4f}")
    print(f"  Max Drawdown: {test_maxdd:.4f} ({test_maxdd*100:.2f}%)")
    print(f"  Cum Return:  {cum_ret:.4f} ({cum_ret*100:.2f}%)")
    print(f"  Turnover:    {mean_turnover:.4f}")

    # Reference from original lambda=0.05 (no risk-aware obs)
    ORIG_TEST_SHARPE = 2.315861
    ORIG_TEST_MAXDD = 0.082428
    HMM_TEST_MAXDD = 0.043140
    HMM_TEST_SHARPE = 2.460113

    print("\nComparison:")
    print(f"  RL λ=0.05 (original, seed 17):  Sharpe={ORIG_TEST_SHARPE:.4f}, MaxDD={ORIG_TEST_MAXDD*100:.2f}%")
    print(f"  RL λ=0.05 + risk_aware_obs:      Sharpe={test_sharpe:.4f}, MaxDD={test_maxdd*100:.2f}%")
    print(f"  HMM Regime (reference):          Sharpe={HMM_TEST_SHARPE:.4f}, MaxDD={HMM_TEST_MAXDD*100:.2f}%")

    dd_gap_original = ORIG_TEST_MAXDD - HMM_TEST_MAXDD
    dd_gap_risk_aware = test_maxdd - HMM_TEST_MAXDD
    dd_gap_closed_pct = (dd_gap_original - dd_gap_risk_aware) / dd_gap_original * 100 if dd_gap_original > 0 else 0.0
    print(f"\n  Drawdown gap vs HMM (original): {dd_gap_original*100:.2f}%")
    print(f"  Drawdown gap vs HMM (risk-aware): {dd_gap_risk_aware*100:.2f}%")
    print(f"  Gap closed: {dd_gap_closed_pct:.1f}%")

    # Save results
    results = {
        "config": {
            "lambda": LAMBDA,
            "seed": SEED,
            "risk_aware_obs": True,
            "selected_checkpoint_timestep": selected_timestep,
            "validation_sharpe": round(selected_val_sharpe, 6),
        },
        "test_metrics": {
            "annualized_sharpe": round(test_sharpe, 6),
            "max_drawdown": round(test_maxdd, 6),
            "cumulative_return": round(cum_ret, 6),
            "mean_daily_turnover": round(mean_turnover, 6),
            "negative_return_days": neg_days,
            "n_steps": len(rewards),
            "date_start": dates_list[0],
            "date_end": dates_list[-1],
        },
        "comparison": {
            "original_lambda_0.05_sharpe": ORIG_TEST_SHARPE,
            "original_lambda_0.05_maxdd": ORIG_TEST_MAXDD,
            "hmm_sharpe": HMM_TEST_SHARPE,
            "hmm_maxdd": HMM_TEST_MAXDD,
            "dd_gap_original_vs_hmm": round(dd_gap_original, 6),
            "dd_gap_risk_aware_vs_hmm": round(dd_gap_risk_aware, 6),
            "dd_gap_closed_pct": round(dd_gap_closed_pct, 1),
        },
    }
    results_path = PROJECT_ROOT / "data/processed/partc_results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nPart C results saved: {results_path}")


if __name__ == "__main__":
    main()
