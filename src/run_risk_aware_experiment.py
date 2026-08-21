"""FINAL EXPERIMENT: risk-aware PPO via causal drawdown-penalty reward.

Question: "Can explicit risk-aware reward shaping cause PPO to de-risk during
an unseen adverse regime?"

Exactly ONE change vs the frozen COVID baseline:

    reward = net_return - 0.05 * turnover  -  ALPHA * drawdown

where ``drawdown`` is the peak-to-current fractional decline of the portfolio
equity curve measured after each step's return is realised (strictly causal;
no future/validation/test information enters the reward).

Everything else is identical to the frozen baseline (windows/covid):
same encoder latents, splits, PPO hyperparameters, 20,480 timesteps budget,
argmax validation-Sharpe checkpoint selection, 5 bps costs, simplex actions,
and the same 8 seeds [17, 23, 41, 7, 13, 29, 37, 53].

Artifacts are written under data/processed/windows/covid_risk_aware/ so no
baseline artifact is touched.

Usage:
    python src/run_risk_aware_experiment.py [--resume]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from baselines import make_test_environment, rollout
from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import PPOConfig, train_policy

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet"
LATENT_PATH = PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet"
CUTOFFS_PATH = PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json"
OUTPUT_ROOT = PROJECT_ROOT / "data/processed/windows/covid_risk_aware"

LAMBDA = 0.05          # identical to frozen baseline turnover penalty
ALPHA = 0.1            # single pre-registered drawdown-penalty scale (see report)
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]  # identical to frozen baseline


def exposure_stats(target_weights: np.ndarray) -> dict:
    """Equity-exposure diagnostics from a (T, n_assets) target-weight matrix."""
    equity = target_weights[:, :-1].sum(axis=1)
    return {
        "mean_equity_exposure": round(float(equity.mean()), 6),
        "min_equity_exposure": round(float(equity.min()), 6),
        "max_equity_exposure": round(float(equity.max()), 6),
        "final_equity_exposure": round(float(equity[-1]), 6),
    }


def run_seed(seed: int) -> dict:
    """Train and evaluate the risk-aware PPO for one seed."""
    output_dir = OUTPUT_ROOT / f"seed_{seed}"
    figures_dir = PROJECT_ROOT / f"reports/figures/risk_aware/seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TRAINING: lambda={LAMBDA}, alpha={ALPHA}, seed={seed}")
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

    start_time = time.time()
    result = train_policy(
        FEATURES_PATH,
        LATENT_PATH,
        CUTOFFS_PATH,
        output_dir,
        figures_dir,
        config,
        turnover_penalty_lambda=LAMBDA,
        selection_mode="argmax",
        drawdown_penalty_alpha=ALPHA,
    )
    wall_clock = time.time() - start_time

    diagnostics = result["diagnostics"]
    val_sharpe = diagnostics["selected_validation_sharpe"]
    checkpoint_step = diagnostics["selected_checkpoint_timestep"]
    selected_ckpt = Path(result["selected_checkpoint_path"])

    print(f"\nTraining done: seed={seed}, val_sharpe={val_sharpe:.4f}, step={checkpoint_step}")

    # Test evaluation through the identical test environment used by the baseline.
    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    rl_result = run_rl_test(selected_ckpt, data, CUTOFFS_PATH)
    test_metrics = compute_all_metrics(rl_result, f"RL risk-aware α={ALPHA} seed={seed}")

    print(
        f"Test: Sharpe={test_metrics['annualized_sharpe']:.4f}, "
        f"MaxDD={test_metrics['max_drawdown']:.4f}, "
        f"CumRet={test_metrics['cumulative_return']:.4f}"
    )

    return {
        "seed": seed,
        "lambda": LAMBDA,
        "alpha": ALPHA,
        "selection_mode": "argmax",
        "selected_checkpoint_timestep": checkpoint_step,
        "validation_sharpe": round(val_sharpe, 6),
        "test_sharpe": round(test_metrics["annualized_sharpe"], 6),
        "test_max_drawdown": round(test_metrics["max_drawdown"], 6),
        "test_cumulative_return": round(test_metrics["cumulative_return"], 6),
        "test_mean_turnover": round(test_metrics["mean_daily_turnover"], 6),
        **exposure_stats(rl_result.target_weights),
        "checkpoint_path": str(selected_ckpt),
        "wall_clock_seconds": round(wall_clock, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Risk-aware (drawdown-penalty) PPO multi-seed run.")
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip seeds already present in the existing multiseed_results.json.",
    )
    args = parser.parse_args()

    summary_path = OUTPUT_ROOT / "multiseed_results.json"
    results: list[dict] = []
    completed_seeds: set[int] = set()
    if args.resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            ckpt = Path(r["checkpoint_path"])
            if ckpt.is_file() and ckpt.stat().st_size > 1000:
                results.append(r)
                completed_seeds.add(r["seed"])
        print(f"Resuming: {len(completed_seeds)} seeds already done: {sorted(completed_seeds)}")

    for seed in SEEDS:
        if seed in completed_seeds:
            print(f"Skipping seed {seed} (already completed)")
            continue
        results.append(run_seed(seed))
        out = {
            "config": {"lambda": LAMBDA, "alpha": ALPHA, "seeds": SEEDS, "selection_mode": "argmax"},
            "results": results,
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    sharpes = [r["test_sharpe"] for r in results]
    print("\n" + "=" * 100)
    print(f"RISK-AWARE MULTI-SEED TABLE  (lambda={LAMBDA}, alpha={ALPHA}, selection=argmax)")
    print("=" * 100)
    print(f"{'Seed':>6}  {'Val Sharpe':>12}  {'Test Sharpe':>12}  {'Test MaxDD':>10}  "
          f"{'MeanEq':>8}  {'MinEq':>8}  {'Turnover':>9}  {'Ckpt':>8}")
    print("-" * 100)
    for r in results:
        print(
            f"{r['seed']:>6}  {r['validation_sharpe']:>12.4f}  {r['test_sharpe']:>12.4f}"
            f"  {r['test_max_drawdown']:>10.4f}  {r['mean_equity_exposure']:>8.4f}"
            f"  {r['min_equity_exposure']:>8.4f}  {r['test_mean_turnover']:>9.4f}"
            f"  {r['selected_checkpoint_timestep']:>8,}"
        )
    print("-" * 100)
    print(f"{'Mean':>6}  {'':>12}  {float(np.mean(sharpes)):>12.4f}")
    print(f"{'Std':>6}  {'':>12}  {float(np.std(sharpes, ddof=1)):>12.4f}")
    print("=" * 100)
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
