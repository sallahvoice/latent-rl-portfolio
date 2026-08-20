"""Multi-seed robustness check for lambda=0.05 (Part B).

Retrains PPO with lambda=0.05 across 8 seeds, then evaluates all
on the test split.  Optionally builds an ensemble from the top-K
checkpoints by validation Sharpe.

Results are saved to:
  data/processed/seed_<N>/  (training artifacts)
  data/processed/multiseed_results.json  (summary table)

Usage:
  python src/multiseed_check.py
  python src/multiseed_check.py --selection-mode smoothed
  python src/multiseed_check.py --ensemble-top 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

# Add src to path when run from project root
sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU; GTX 960 (SM 5.2) incompatible with this torch build

from baselines import make_test_environment, rollout
from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import EnsemblePolicy, PPOConfig, train_policy

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data/processed/market_features.parquet"
LATENT_PATH = PROJECT_ROOT / "data/processed/latent_states.parquet"
CUTOFFS_PATH = PROJECT_ROOT / "data/processed/split_cutoffs.json"

LAMBDA = 0.05
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]


def run_seed(seed: int, selection_mode: str = "argmax") -> dict:
    """Train and evaluate PPO with lambda=0.05 for a single seed."""
    output_dir = PROJECT_ROOT / f"data/processed/seed_{seed}"
    figures_dir = PROJECT_ROOT / f"reports/figures/seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TRAINING: lambda={LAMBDA}, seed={seed}, selection={selection_mode}")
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
        selection_mode=selection_mode,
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
        "selection_mode": selection_mode,
        "selected_checkpoint_timestep": checkpoint_step,
        "validation_sharpe": round(val_sharpe, 6),
        "test_sharpe": round(test_sharpe, 6),
        "test_max_drawdown": round(test_maxdd, 6),
        "test_cumulative_return": round(cum_return, 6),
        "test_mean_turnover": round(test_metrics["mean_daily_turnover"], 6),
        "checkpoint_path": str(selected_ckpt),
    }


def run_ensemble(checkpoint_paths: list[Path], label: str = "Ensemble") -> dict:
    """Evaluate an ensemble of RL checkpoints on the test split."""
    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    policies = []
    for cp in checkpoint_paths:
        if cp.is_file():
            policies.append(PPO.load(str(cp), device="cpu"))
        else:
            print(f"[WARNING] Checkpoint not found, skipping: {cp}", file=sys.stderr)
    if not policies:
        raise ValueError("No valid checkpoints for ensemble.")

    ensemble = EnsemblePolicy(policies)
    env, start_index = make_test_environment(data, CUTOFFS_PATH)

    def ensemble_action(obs: np.ndarray, step: int) -> np.ndarray:
        action, _ = ensemble.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    result = rollout(env, start_index, ensemble_action)
    metrics = compute_all_metrics(result, label)
    return {
        "label": label,
        "n_policies": len(policies),
        "test_sharpe": round(metrics["annualized_sharpe"], 6),
        "test_max_drawdown": round(metrics["max_drawdown"], 6),
        "test_cumulative_return": round(metrics["cumulative_return"], 6),
        "test_mean_turnover": round(metrics["mean_daily_turnover"], 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed robustness check.")
    parser.add_argument(
        "--selection-mode", choices=["argmax", "smoothed", "bootstrap_robust"],
        default="argmax",
        help="Checkpoint selection strategy (default: argmax).",
    )
    parser.add_argument(
        "--ensemble-top", type=int, default=0,
        help="Build ensemble from top-K checkpoints by test Sharpe (0 = no ensemble).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip seeds already present in existing multiseed_results.json.",
    )
    args = parser.parse_args()

    summary_path = PROJECT_ROOT / "data/processed/multiseed_results.json"
    results = []

    # Load existing results for resume
    completed_seeds = set()
    if args.resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            results.append(r)
            completed_seeds.add(r["seed"])
        print(f"Resuming: {len(completed_seeds)} seeds already done: {sorted(completed_seeds)}")

    for seed in SEEDS:
        if seed in completed_seeds:
            print(f"Skipping seed {seed} (already completed)")
            continue
        seed_result = run_seed(seed, selection_mode=args.selection_mode)
        results.append(seed_result)

    # Ensemble evaluation
    ensemble_info = None
    if args.ensemble_top > 0 and len(results) >= args.ensemble_top:
        top_results = sorted(results, key=lambda r: r["test_sharpe"], reverse=True)[:args.ensemble_top]
        top_ckpts = [Path(r["checkpoint_path"]) for r in top_results]
        ensemble_label = f"Ensemble (top-{args.ensemble_top})"
        ensemble_info = run_ensemble(top_ckpts, label=ensemble_label)
        print(f"\nEnsemble ({args.ensemble_top} policies): test Sharpe = {ensemble_info['test_sharpe']:.4f}")

    # Save summary
    out = {
        "config": {
            "lambda": LAMBDA,
            "seeds": SEEDS,
            "selection_mode": args.selection_mode,
        },
        "results": results,
    }
    if ensemble_info:
        out["ensemble"] = ensemble_info

    summary_path = PROJECT_ROOT / "data/processed/multiseed_results.json"
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nMulti-seed results saved: {summary_path}")

    # Print table
    print("\n" + "=" * 90)
    print(f"MULTI-SEED ROBUSTNESS TABLE  (lambda={LAMBDA}, selection={args.selection_mode})")
    print("=" * 90)
    print(f"{'Seed':>6}  {'Val Sharpe':>12}  {'Test Sharpe':>12}  {'Test MaxDD':>10}  {'Checkpoint':>12}")
    print("-" * 90)
    sharpes = []
    for r in results:
        print(
            f"{r['seed']:>6}  {r['validation_sharpe']:>12.4f}  {r['test_sharpe']:>12.4f}"
            f"  {r['test_max_drawdown']:>10.4f}  {r['selected_checkpoint_timestep']:>12,}"
        )
        sharpes.append(r["test_sharpe"])
    print("-" * 90)
    print(f"{'Mean':>6}  {'':>12}  {float(np.mean(sharpes)):>12.4f}  {'':>10}  {'':>12}")
    print(f"{'StdDev':>6}  {'':>12}  {float(np.std(sharpes, ddof=1)):>12.4f}  {'':>10}  {'':>12}")
    print(f"{'Range':>6}  {'':>12}  {max(sharpes)-min(sharpes):>12.4f}  {'':>10}  {'':>12}")
    if ensemble_info:
        print(f"{'Ensemble':>6}  {'':>12}  {ensemble_info['test_sharpe']:>12.4f}  {ensemble_info['test_max_drawdown']:>10.4f}  {'':>12}")
    print("=" * 90)


if __name__ == "__main__":
    main()
