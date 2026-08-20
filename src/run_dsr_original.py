"""Run the DSR-reward PPO comparison on the original (2013-2018) window.

The original window's artifacts live directly under data/processed/ and are
never touched: DSR checkpoints and results go to a separate directory so the
turnover-penalized-reward runs remain intact for comparison.

Usage:
    python src/run_dsr_original.py                 # train + evaluate 8 seeds
    python src/run_dsr_original.py --resume        # skip seeds already done
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import PPOConfig, train_policy

PROJECT_ROOT = Path(__file__).parent.parent
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]
LAMBDA = 0.05
DSR_ETA = 0.1
DSR_DIR = PROJECT_ROOT / "data" / "processed" / "windows" / "dsr_original"

FEATURES = PROJECT_ROOT / "data" / "processed" / "market_features.parquet"
LATENT = PROJECT_ROOT / "data" / "processed" / "latent_states.parquet"
CUTOFFS = PROJECT_ROOT / "data" / "processed" / "split_cutoffs.json"


def run_seed(seed: int) -> dict:
    seed_dir = DSR_DIR / f"seed_{seed}"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / "dsr_original" / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    config = PPOConfig(total_timesteps=20_000, evaluation_frequency=2_000, seed=seed)
    t0 = time.time()
    result = train_policy(
        features_path=FEATURES,
        latent_path=LATENT,
        cutoffs_path=CUTOFFS,
        output_directory=seed_dir,
        figures_directory=figures_dir,
        config=config,
        turnover_penalty_lambda=LAMBDA,
        selection_mode="argmax",
        reward_mode="dsr",
    )
    t1 = time.time()

    data = load_environment_data(FEATURES, LATENT, CUTOFFS)
    rl_result = run_rl_test(Path(result["selected_checkpoint_path"]), data, CUTOFFS)
    test_metrics = compute_all_metrics(rl_result, f"RL-DSR seed={seed}")

    return {
        "seed": seed,
        "lambda": LAMBDA,
        "reward_mode": "dsr",
        "dsr_eta": DSR_ETA,
        "selected_checkpoint_timestep": result["selected_checkpoint_timestep"],
        "validation_sharpe": round(result["diagnostics"]["selected_validation_sharpe"], 6),
        "test_sharpe": round(test_metrics["annualized_sharpe"], 6),
        "test_max_drawdown": round(test_metrics["max_drawdown"], 6),
        "test_cumulative_return": round(test_metrics["cumulative_return"], 6),
        "test_mean_turnover": round(test_metrics["mean_daily_turnover"], 6),
        "checkpoint_path": result["selected_checkpoint_path"],
        "wall_clock_seconds": round(t1 - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Skip seeds already in results.json.")
    args = parser.parse_args()

    DSR_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = DSR_DIR / "multiseed_results.json"

    results = []
    completed = set()
    if args.resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            results.append(r)
            completed.add(r["seed"])
        print(f"[DSR] Resuming: {len(completed)} seeds already done")

    for seed in SEEDS:
        if seed in completed:
            print(f"[DSR] Skipping seed {seed} (already done)")
            continue
        print(f"\n[DSR] Training seed={seed}, lambda={LAMBDA}, reward=dsr(eta={DSR_ETA})...")
        seed_result = run_seed(seed)
        results.append(seed_result)
        print(f"  Seed {seed}: val_sharpe={seed_result['validation_sharpe']:.4f}, "
              f"test_sharpe={seed_result['test_sharpe']:.4f}, "
              f"cumret={seed_result['test_cumulative_return']:+.4%}, "
              f"time={seed_result['wall_clock_seconds']:.1f}s")
        summary_path.write_text(
            json.dumps({"config": {"lambda": LAMBDA, "seeds": SEEDS, "reward_mode": "dsr", "dsr_eta": DSR_ETA},
                        "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"\n{'='*72}")
    print(f"DSR-REWARD MULTI-SEED — ORIGINAL WINDOW (lambda={LAMBDA}, eta={DSR_ETA})")
    print(f"{'='*72}")
    print(f"{'Seed':>6}  {'Val Sharpe':>11}  {'Test Sharpe':>11}  {'MaxDD':>8}  {'CumRet':>9}  {'Time':>7}")
    print(f"{'-'*72}")
    for r in results:
        print(f"{r['seed']:>6}  {r['validation_sharpe']:>11.4f}  {r['test_sharpe']:>11.4f}"
              f"  {r['test_max_drawdown']:>8.4f}  {r['test_cumulative_return']:>+9.4f}"
              f"  {r['wall_clock_seconds']:>6.1f}s")
    sharpes = [r["test_sharpe"] for r in results]
    print(f"{'-'*72}")
    print(f"{'Mean':>6}  {'':>11}  {float(np.mean(sharpes)):>11.4f}")
    print(f"{'StdDev':>6}  {'':>11}  {float(np.std(sharpes, ddof=1)):>11.4f}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()