"""Phase 5 research: walk-forward validation across market regimes (covid window).

The three research windows are separate datasets, so walk-forward folds are
constructed *within* the longest continuous span — the covid window
(2018-01-31 → 2022-06-29, 1111 trading days, 8 tickers).  This period contains
the 2020 COVID crash, the 2021 recovery, and the start of the 2022 rate-hike
regime, giving well-separated regimes to test robustness against.

Design (leakage-safe by construction):

  * Expanding training window: every fold's train split starts at the first
    data date; the train/validation/test cutoffs partition the full index with
    no gaps or overlap (enforced by ``load_split_positions``).
  * The LSTM encoder is *re-trained per fold* on the fold's train split only
    (its Standardizer is fit on train only), producing fold-specific latent
    states.  This is the honest walk-forward protocol: no future information
    leaks into the frozen observations.
  * The HMM is fit on the fold's train data only.
  * PPO is trained on the fold's train split with validation-split checkpoint
    selection (exactly the main-pipeline protocol), then rolled out on the
    *untouched* test suffix.
  * Strategies compared per fold: RL (λ=0.05, argmax selection, a small fixed
    seed set), HMM 2-state hard, HMM 3-state soft, and Buy-and-Hold.

The three folds are:

    Fold 1: train →2019-12-31, val 2020-01-02→2020-06-30, test 2020-07-01→end
    Fold 2: train →2020-12-31, val 2021-01-01→2021-06-30, test 2021-07-01→end
    Fold 3: train →2022-01-31, val 2022-02-01→2022-04-29, test 2022-05-02→end

Each fold's test thus covers a *different* market regime, and the folds share
an expanding history.

Reproducible from:
    python src/walk_forward.py
    python src/walk_forward.py --fold 2
    python src/walk_forward.py --total-timesteps 20000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from baselines import _EQUITY_FRACTIONS, HMMPolicy, _aggregate_features, fit_hmm, make_test_environment, rollout
from encoder import EncoderConfig, build_artifacts
from env import load_environment_data
from evaluate import annualized_sharpe, max_drawdown
from rl_agent import PPOConfig, train_policy
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).parent.parent

FEATURES = PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet"
LATENTS = PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet"
CUTOFFS = PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/walk_forward"
FIGURES_DIR = PROJECT_ROOT / "reports/figures/walk_forward"

RL_SEEDS = [13, 17, 37]


@dataclass
class Fold:
    """One walk-forward fold: expanding train, disjoint validation, untouched test."""

    name: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str


FOLDS = [
    Fold("fold1", "2019-12-31", "2020-01-02", "2020-06-30", "2020-07-01"),
    Fold("fold2", "2020-12-31", "2021-01-04", "2021-06-30", "2021-07-01"),
    Fold("fold3", "2022-01-31", "2022-02-01", "2022-04-29", "2022-05-02"),
]


def fold_cutoffs(fold: Fold, index: pd.DatetimeIndex) -> dict[str, dict[str, str]]:
    return {
        "train": {"start": str(index[0].date()), "end": fold.train_end},
        "validation": {"start": fold.val_start, "end": fold.val_end},
        "test": {"start": fold.test_start, "end": str(index[-1].date())},
    }


def run_fold(fold: Fold, total_timesteps: int, seeds: list[int]) -> dict[str, object]:
    features = pd.read_parquet(FEATURES)
    index = features.index
    cutoffs = fold_cutoffs(fold, index)
    workdir = OUTPUT_DIR / fold.name
    workdir.mkdir(parents=True, exist_ok=True)
    cutoffs_path = workdir / "split_cutoffs.json"
    cutoffs_path.write_text(json.dumps(cutoffs, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'='*90}\nFOLD {fold.name}: train→{fold.train_end}, val {fold.val_start}..{fold.val_end}, "
          f"test {fold.test_start}..{index[-1].date()}\n{'='*90}")

    # ---- 1. Re-train the LSTM encoder on train split only ----
    print("\n[1/5] Re-training encoder on fold train split (train-only standardizer)...")
    t0 = time.time()
    encoder_config = EncoderConfig(epochs=80, seed=7)
    enc = build_artifacts(
        FEATURES, cutoffs_path, workdir / "encoder", FIGURES_DIR / fold.name, encoder_config, "cpu"
    )
    fold_latents = workdir / "encoder" / "latent_states.parquet"
    print(f"      encoder done in {time.time()-t0:.1f}s, best_epoch={enc['best_epoch']}")

    # ---- 2. Fit HMM on train split only ----
    print("\n[2/5] Fitting HMM on fold train split...")
    cutoffs_data = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    train_end_pos = int(index.get_loc(pd.Timestamp(cutoffs_data["train"]["end"]))) + 1
    tickers = tuple(dict.fromkeys(c.split("__", 1)[0] for c in features.columns))
    hmm2 = fit_hmm(features, tickers, train_end_pos, n_states=2, random_state=42)
    hmm3 = fit_hmm(features, tickers, train_end_pos, n_states=3, random_state=42)
    hmm2_summary = hmm2.state_summary()
    print(f"      HMM2 train days/state: "
          f"{[hmm2_summary['equity_fractions_by_vol_rank'][f'state_{i}_vol_rank_{i}']['train_days_assigned'] for i in range(2)]}")

    # ---- 3. Load fold environment data ----
    print("\n[3/5] Loading fold environment data...")
    data = load_environment_data(FEATURES, fold_latents, cutoffs_path)

    # ---- 4. Train PPO (val-split checkpoint selection) for each seed ----
    print("\n[4/5] Training PPO per seed (val-split checkpoint selection)...")
    rl_checkpoints: dict[str, Path] = {}
    for seed in seeds:
        t0 = time.time()
        ppo_config = PPOConfig(total_timesteps=total_timesteps, seed=seed)
        result = train_policy(
            FEATURES, fold_latents, cutoffs_path, workdir / f"rl_seed_{seed}", FIGURES_DIR / fold.name,
            ppo_config, turnover_penalty_lambda=0.0, selection_mode="argmax", reward_mode="return",
        )
        rl_checkpoints[str(seed)] = Path(result["model_path"])
        print(f"      seed {seed}: train+select done in {time.time()-t0:.1f}s "
              f"(val_sharpe={result['diagnostics']['validation_sharpe']:.4f})")

    # ---- 5. Roll out all strategies on the untouched test suffix ----
    print("\n[5/5] Rolling out strategies on the untouched test suffix...")
    test_env, test_start_index = make_test_environment(data, cutoffs_path)
    cutoffs_data = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(index.get_loc(pd.Timestamp(cutoffs_data["test"]["start"])))
    test_end_pos = int(index.get_loc(pd.Timestamp(cutoffs_data["test"]["end"])))

    agg = _aggregate_features(features, tickers)

    def equity_from_hard(hmm, soft: bool) -> np.ndarray:
        equity_fracs = np.asarray(_EQUITY_FRACTIONS[hmm.n_states], dtype=np.float64)
        per_state = np.empty(hmm.n_states, dtype=np.float64)
        for rank_i, state_i in enumerate(hmm.vol_rank):
            per_state[state_i] = equity_fracs[rank_i]
        policy = HMMPolicy(hmm, features, tickers, test_start_pos)
        if soft:
            return rollout(test_env, test_start_index, lambda obs, step: policy.allocate_soft(obs, step, per_state))
        return rollout(test_env, test_start_index, policy)

    def rollout_rl(seed: str) -> object:
        model = PPO.load(str(rl_checkpoints[seed]), device="cpu")

        def policy(obs, step):
            action, _ = model.predict(obs, deterministic=True)
            return action

        return rollout(test_env, test_start_index, policy)

    strategies: dict[str, object] = {
        "RL_ens": None,
        "HMM2_hard": None,
        "HMM2_soft": None,
        "HMM3_soft": None,
        "BuyHold": None,
    }
    strategies["HMM2_hard"] = equity_from_hard(hmm2, soft=False)
    strategies["HMM2_soft"] = equity_from_hard(hmm2, soft=True)
    strategies["HMM3_soft"] = equity_from_hard(hmm3, soft=True)
    rl_results = {str(seed): rollout_rl(str(seed)) for seed in seeds}
    strategies["RL_ens"] = None  # ensemble computed by averaging per-day net returns below

    # Ensemble: mean of per-day net returns across seeds (equal-weight ensemble)
    ens_returns = np.mean(np.vstack([rl_results[s].net_returns for s in map(str, seeds)]), axis=0)
    class _Ens:
        net_returns = ens_returns
        turnovers = np.mean(np.vstack([rl_results[s].turnovers for s in map(str, seeds)]), axis=0)
    strategies["RL_ens"] = _Ens()

    # Buy & Hold: equal-weight, buy once then let drift (zero rebalancing turnover)
    env_bh, _ = make_test_environment(data, cutoffs_path)
    from baselines import BuyAndHoldPolicy
    strategies["BuyHold"] = rollout(env_bh, test_start_index, BuyAndHoldPolicy(env_bh))

    # ---- Metrics per strategy ----
    metrics: dict[str, object] = {}
    for name, result in strategies.items():
        r = np.asarray(result.net_returns, dtype=np.float64)
        metrics[name] = {
            "cumulative_return": round(float(np.prod(1.0 + r) - 1.0), 6),
            "annualized_sharpe": round(float(annualized_sharpe(r)), 6),
            "max_drawdown": round(float(max_drawdown(r)), 6),
            "mean_daily_turnover": round(float(np.mean(result.turnovers)), 6),
            "n_steps": int(len(r)),
        }
        print(f"      {name:<10} cum_ret={metrics[name]['cumulative_return']:+.4%} "
              f"sharpe={metrics[name]['annualized_sharpe']:.4f} "
              f"maxdd={metrics[name]['max_drawdown']:.4%} turn={metrics[name]['mean_daily_turnover']:.4%}")

    results = {
        "fold": fold.name,
        "cutoffs": cutoffs,
        "encoder": {"best_epoch": enc["best_epoch"], "final_validation_loss": enc["final_validation_loss"]},
        "hmm2_train_days_by_state": [
            hmm2.state_summary()["equity_fractions_by_vol_rank"][f"state_{i}_vol_rank_{i}"]["train_days_assigned"]
            for i in range(2)
        ],
        "rl_seeds": list(seeds),
        "rl_individual": {},
        "metrics": metrics,
    }
    # attach per-seed val sharpe from diagnostics
    for s in seeds:
        diag = json.loads((workdir / f"rl_seed_{s}" / "ppo_validation_diagnostics.json").read_text(encoding="utf-8"))
        results["rl_individual"][str(s)] = {"val_sharpe": round(float(diag["validation_sharpe"]), 6)}
    results_path = workdir / "fold_results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {results_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward validation on the covid window.")
    parser.add_argument("--fold", type=str, default=None, help="Run only one fold (fold1/fold2/fold3).")
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--seeds", type=str, default=",".join(map(str, RL_SEEDS)))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    if args.fold:
        folds = [f for f in FOLDS if f.name == args.fold]
    else:
        folds = FOLDS
    all_results = {}
    for fold in folds:
        all_results[fold.name] = run_fold(fold, args.total_timesteps, seeds)

    summary_path = OUTPUT_DIR / "walk_forward_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")

    # ---- Compact table ----
    print("\n" + "=" * 110)
    print("WALK-FORWARD SUMMARY (covid window, test suffixes untouched)")
    print("=" * 110)
    strategies_order = ["RL_ens", "HMM2_hard", "HMM2_soft", "HMM3_soft", "BuyHold"]
    header = f"{'Fold':<8} {'Test period':<28} {'Strategy':<10} {'CumRet':>9} {'Sharpe':>8} {'MaxDD':>9} {'Turnover':>9}"
    print(header)
    print("-" * len(header))
    for fold in all_results.values():
        tc = fold["cutoffs"]
        test_label = f"{tc['test']['start']}→{tc['test']['end']}"
        for strat in strategies_order:
            m = fold["metrics"][strat]
            print(f"{fold['fold']:<8} {test_label:<28} {strat:<10} {m['cumulative_return']:>+9.4%} "
                  f"{m['annualized_sharpe']:>8.4f} {m['max_drawdown']:>9.4%} {m['mean_daily_turnover']:>9.4%}")
        print()


if __name__ == "__main__":
    main()