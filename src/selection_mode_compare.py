"""Offline checkpoint-selection comparison for all evaluation windows.

Re-selects the best checkpoint under each of the three selection strategies
(argmax, smoothed, bootstrap_robust) from the *preserved* per-step checkpoints,
without retraining.  Each strategy's selected checkpoint is then rolled out on
the test split and scored with the standard metrics.

Because ``bootstrap_robust`` needs the daily validation returns of every
candidate checkpoint (not stored in the training log), each candidate policy is
re-rolled out on the validation split here.  This is deterministic and cheap.

Usage:
    python src/selection_mode_compare.py [--window original|covid|rate_hike]
    python src/selection_mode_compare.py            # all windows
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from baselines import make_test_environment, rollout
from env import load_environment_data
from evaluate import compute_all_metrics
from rl_agent import (
    CheckpointRecord,
    PPOConfig,
    make_full_validation_environment,
    rollout_policy,
    select_best_checkpoint_argmax,
    select_best_checkpoint_bootstrap_robust,
    select_best_checkpoint_smoothed,
    split_bounds,
)

PROJECT_ROOT = Path(__file__).parent.parent

WINDOW_PATHS = {
    "original": {
        "features": PROJECT_ROOT / "data/processed/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/split_cutoffs.json",
        "seed_dirs": {
            17: PROJECT_ROOT / "data/processed/lambda_0.05",
            23: PROJECT_ROOT / "data/processed/seed_23",
            41: PROJECT_ROOT / "data/processed/seed_41",
            7: PROJECT_ROOT / "data/processed/seed_7",
            13: PROJECT_ROOT / "data/processed/seed_13",
            29: PROJECT_ROOT / "data/processed/seed_29",
            37: PROJECT_ROOT / "data/processed/seed_37",
            53: PROJECT_ROOT / "data/processed/seed_53",
        },
    },
    "covid": {
        "features": PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json",
        "seed_dirs": {s: PROJECT_ROOT / f"data/processed/windows/covid/seed_{s}" for s in (17, 23, 41, 7, 13, 29, 37, 53)},
    },
    "rate_hike": {
        "features": PROJECT_ROOT / "data/processed/windows/rate_hike/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/rate_hike/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/rate_hike/split_cutoffs.json",
        "seed_dirs": {s: PROJECT_ROOT / f"data/processed/windows/rate_hike/seed_{s}" for s in (17, 23, 41, 7, 13, 29, 37, 53)},
    },
}

SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]
STRATEGIES = ["argmax", "smoothed", "bootstrap_robust"]


def _checkpoint_records(seed_dir: Path, validation_env, validation_start: int) -> list[CheckpointRecord]:
    """Rebuild CheckpointRecords from the preserved per-step checkpoint files."""
    ckpt_dir = seed_dir / "ppo_checkpoints"
    log_path = seed_dir / "ppo_training_log.csv"
    if not log_path.exists():
        return []
    log = pd.read_csv(log_path)
    records = []
    for _, row in log.iterrows():
        ckpt_path = Path(row["checkpoint_path"])
        if not ckpt_path.is_file():
            continue
        val_sharpe = float(row["validation_sharpe"])
        if not np.isfinite(val_sharpe):
            continue
        # Re-rollout the exact saved weights on the validation split to recover
        # the daily returns needed by bootstrap_robust.
        model = PPO.load(str(ckpt_path), device="cpu")
        vr = rollout_policy(model, validation_env, validation_start)
        records.append(
            CheckpointRecord(step=int(row["timesteps"]), path=str(ckpt_path),
                             val_sharpe=val_sharpe, val_returns=vr.rewards.copy())
        )
    return records


def evaluate_ckpt_on_test(ckpt_path: Path, data, cutoffs_path: Path) -> dict:
    """Rollout a single checkpoint on the test split and score it."""
    model = PPO.load(str(ckpt_path), device="cpu")

    def action_fn(obs: np.ndarray, step: int) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    env, start_idx = make_test_environment(data, cutoffs_path)
    result = rollout(env, start_idx, action_fn)
    metrics = compute_all_metrics(result, "RL")
    return {
        "sharpe": float(metrics["annualized_sharpe"]),
        "cumulative_return": float(metrics["cumulative_return"]),
        "max_drawdown": float(metrics["max_drawdown"]),
        "mean_turnover": float(metrics["mean_daily_turnover"]),
    }


def run_window(window_name: str) -> dict:
    cfg = WINDOW_PATHS[window_name]
    data = load_environment_data(cfg["features"], cfg["latents"], cfg["cutoffs"])
    bounds = split_bounds(data.dates, cfg["cutoffs"])
    validation_env = make_full_validation_environment(data, bounds["validation"])
    validation_start = bounds["validation"][0] - 1

    per_seed = {}
    for seed in SEEDS:
        seed_dir = cfg["seed_dirs"][seed]
        records = _checkpoint_records(seed_dir, validation_env, validation_start)
        if not records:
            print(f"[{window_name}] seed {seed}: no preserved checkpoints — skipping")
            continue
        seed_row = {"n_checkpoints": len(records), "strategies": {}}
        for strat in STRATEGIES:
            select_fn = {
                "argmax": select_best_checkpoint_argmax,
                "smoothed": select_best_checkpoint_smoothed,
                "bootstrap_robust": select_best_checkpoint_bootstrap_robust,
            }[strat]
            try:
                selected = select_fn(records)
            except ValueError:
                continue
            test = evaluate_ckpt_on_test(Path(selected.path), data, cfg["cutoffs"])
            seed_row["strategies"][strat] = {
                "selected_timestep": selected.step,
                "validation_sharpe": float(selected.val_sharpe),
                "test_sharpe": test["sharpe"],
                "test_cumulative_return": test["cumulative_return"],
                "test_max_drawdown": test["max_drawdown"],
                "test_mean_turnover": test["mean_turnover"],
            }
        per_seed[str(seed)] = seed_row
        summary = ", ".join(
            f"{s}={per_seed[str(seed)]['strategies'][s]['test_sharpe']:.3f}"
            for s in per_seed[str(seed)]["strategies"]
        )
        print(f"[{window_name}] seed {seed}: {summary}")

    out = {"window": window_name, "seeds": per_seed}
    out_path = PROJECT_ROOT / f"data/processed/selection_compare_{window_name}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[{window_name}] saved: {out_path}")
    return out


def print_report(out: dict) -> None:
    w = out["window"]
    print(f"\n{'='*110}")
    print(f"SELECTION-MODE COMPARISON — {w.upper()}")
    print(f"{'='*110}")
    header = f"{'Seed':>5} {'Mode':<16} {'SelStep':>8} {'ValSharpe':>10} {'TestSharpe':>11} {'CumRet':>9} {'MaxDD':>7} {'Turnover':>9}"
    print(header)
    print("-" * 110)
    for seed, srow in out["seeds"].items():
        for strat, r in srow["strategies"].items():
            print(f"{seed:>5} {strat:<16} {r['selected_timestep']:>8} {r['validation_sharpe']:>10.4f} "
                  f"{r['test_sharpe']:>11.4f} {r['test_cumulative_return']:>+9.4f} "
                  f"{r['test_max_drawdown']:>7.4f} {r['test_mean_turnover']:>9.4f}")
    print("-" * 110)
    # Aggregate mean across seeds per strategy
    means = {}
    for strat in STRATEGIES:
        vals = [srow["strategies"][strat]["test_sharpe"] for srow in out["seeds"].values() if strat in srow["strategies"]]
        if vals:
            means[strat] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else float("nan"))
    for strat, (m, sd) in means.items():
        print(f"  {strat:<16} mean test Sharpe = {m:.4f} (std={sd:.4f})")
    print("=" * 110)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=["original", "covid", "rate_hike"], default=None,
                        help="Which window to run (default: all).")
    args = parser.parse_args()
    windows = [args.window] if args.window else ["original", "covid", "rate_hike"]
    for w in windows:
        out = run_window(w)
        print_report(out)


if __name__ == "__main__":
    main()