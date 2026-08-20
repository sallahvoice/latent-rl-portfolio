"""Multi-seed robustness check for lambda=0.05 (Part B).

Retrains PPO with lambda=0.05 for seeds 23 and 41, then evaluates both
on the test split.  Results are saved to:
  data/processed/seed_<N>/  (training artifacts)
  data/processed/multiseed_results.json  (summary table)

Usage:
  python src/multiseed_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Add src to path when run from project root
sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU; GTX 960 (SM 5.2) incompatible with this torch build

from baselines import fit_hmm, make_test_environment, rollout
from env import load_environment_data
from evaluate import (
    annualized_sharpe,
    compute_all_metrics,
    max_drawdown,
    run_rl_test,
)
from rl_agent import PPOConfig, train_policy

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data/processed/market_features.parquet"
LATENT_PATH = PROJECT_ROOT / "data/processed/latent_states.parquet"
CUTOFFS_PATH = PROJECT_ROOT / "data/processed/split_cutoffs.json"

LAMBDA = 0.05
SEEDS = [23, 41]

# Reference result from seed 17 (already trained)
SEED17_VAL_SHARPE = 2.746738382133491
SEED17_TEST_SHARPE = 2.315861
SEED17_TEST_MAXDD = 0.082428
SEED17_CHECKPOINT_STEP = 2000


def run_seed(seed: int) -> dict:
    """Train and evaluate PPO with lambda=0.05 for a single seed."""
    output_dir = PROJECT_ROOT / f"data/processed/seed_{seed}"
    figures_dir = PROJECT_ROOT / f"reports/figures/seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TRAINING: lambda={LAMBDA}, seed={seed}")
    print(f"Output:   {output_dir}")
    print(f"{'='*60}")

    config = PPOConfig(
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        total_timesteps=20_000,
        evaluation_frequency=2_000,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_coefficient=0.01,
        seed=seed,
    )

    result = train_policy(
        FEATURES_PATH,
        LATENT_PATH,
        CUTOFFS_PATH,
        output_dir,
        figures_dir,
        config,
        turnover_penalty_lambda=LAMBDA,
    )

    diagnostics = result["diagnostics"]
    val_sharpe = diagnostics["selected_validation_sharpe"]
    checkpoint_step = diagnostics["selected_checkpoint_timestep"]
    selected_ckpt = Path(result["selected_checkpoint_path"])

    print(f"\nTraining done: seed={seed}, val_sharpe={val_sharpe:.4f}, step={checkpoint_step}")

    # Test evaluation
    print(f"\nRunning test rollout: seed={seed}")
    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    rl_result = run_rl_test(selected_ckpt, data, CUTOFFS_PATH)
    test_metrics = compute_all_metrics(rl_result, f"RL λ={LAMBDA} seed={seed}")

    test_sharpe = test_metrics["annualized_sharpe"]
    test_maxdd = test_metrics["max_drawdown"]
    cum_return = test_metrics["cumulative_return"]

    print(f"Test: Sharpe={test_sharpe:.4f}, MaxDD={test_maxdd:.4f}, CumRet={cum_return:.4f}")

    return {
        "seed": seed,
        "lambda": LAMBDA,
        "selected_checkpoint_timestep": checkpoint_step,
        "validation_sharpe": round(val_sharpe, 6),
        "test_sharpe": round(test_sharpe, 6),
        "test_max_drawdown": round(test_maxdd, 6),
        "test_cumulative_return": round(cum_return, 6),
        "test_mean_turnover": round(test_metrics["mean_daily_turnover"], 6),
        "checkpoint_path": str(selected_ckpt),
    }


def main() -> None:
    results = []

    # Reference seed 17 (from prior training)
    seed17_ckpt = PROJECT_ROOT / "data/processed/lambda_0.05/ppo_frozen_latent_policy.zip"
    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    rl_result_17 = run_rl_test(seed17_ckpt, data, CUTOFFS_PATH)
    m17 = compute_all_metrics(rl_result_17, "RL λ=0.05 seed=17")
    results.append({
        "seed": 17,
        "lambda": LAMBDA,
        "selected_checkpoint_timestep": SEED17_CHECKPOINT_STEP,
        "validation_sharpe": round(SEED17_VAL_SHARPE, 6),
        "test_sharpe": round(m17["annualized_sharpe"], 6),
        "test_max_drawdown": round(m17["max_drawdown"], 6),
        "test_cumulative_return": round(m17["cumulative_return"], 6),
        "test_mean_turnover": round(m17["mean_daily_turnover"], 6),
        "checkpoint_path": str(seed17_ckpt),
    })
    print(f"Seed 17 reference: val={SEED17_VAL_SHARPE:.4f}, test={m17['annualized_sharpe']:.4f}")

    # New seeds
    for seed in SEEDS:
        seed_result = run_seed(seed)
        results.append(seed_result)

    # Save summary
    out = {
        "config": {"lambda": LAMBDA, "seeds": [17] + SEEDS},
        "results": results,
    }
    summary_path = PROJECT_ROOT / "data/processed/multiseed_results.json"
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nMulti-seed results saved: {summary_path}")

    # Print table
    print("\n" + "="*80)
    print("MULTI-SEED ROBUSTNESS TABLE  (λ=0.05)")
    print("="*80)
    print(f"{'Seed':>6}  {'Val Sharpe':>12}  {'Test Sharpe':>12}  {'Test MaxDD':>10}  {'Checkpoint':>12}")
    print("-"*80)
    sharpes = []
    for r in results:
        print(
            f"{r['seed']:>6}  {r['validation_sharpe']:>12.4f}  {r['test_sharpe']:>12.4f}"
            f"  {r['test_max_drawdown']:>10.4f}  {r['selected_checkpoint_timestep']:>12,}"
        )
        sharpes.append(r["test_sharpe"])
    print("-"*80)
    print(f"{'Range':>6}  {'':>12}  {max(sharpes)-min(sharpes):>12.4f}  {'':>10}  {'':>12}")
    print(f"{'StdDev':>6}  {'':>12}  {float(np.std(sharpes, ddof=1)):>12.4f}  {'':>10}  {'':>12}")
    print("="*80)


if __name__ == "__main__":
    main()
