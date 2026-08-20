"""Phase 4 research: connect latent shift to PPO failure on the COVID window.

Using the already-preserved PPO checkpoints (no retraining) and the existing
evaluation infrastructure, this analyzes how PPO behaves on the COVID test
period relative to the latent distribution shift:

  * per test day: latent state z_t, Mahalanobis distance from the train latent
    distribution (train-only reference), realized volatility, HMM regime
    (fitted train-only, 3-state), and subsequent realized return
  * per-seed PPO equity exposure and turnover (from preserved checkpoints)
  * how PPO exposure varies across latent-shift buckets vs HMM exposure
  * whether aggressive exposure coincides with high OOD latents / high-vol
    regimes poorly represented in training

Reproducible from:
    python src/ppo_latent_failure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from baselines import (
    _EQUITY_FRACTIONS,
    HMMPolicy,
    _aggregate_features,
    fit_hmm,
    make_test_environment,
    rollout,
)
from env import load_environment_data
from evaluate import run_rl_test
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).parent.parent

WINDOW = "covid"
FEATURES = PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet"
LATENTS = PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet"
CUTOFFS = PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json"
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]


def mahalanobis_matrix(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv_cov = np.linalg.pinv(cov)
    diff = points - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))


def main() -> None:
    data = load_environment_data(FEATURES, LATENTS, CUTOFFS)
    features = pd.read_parquet(FEATURES)
    cutoffs = json.loads(CUTOFFS.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    test_end_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["end"]))) + 1
    test_slice = slice(test_start_pos, test_end_pos)
    test_dates = data.dates[test_slice]
    n_test = test_end_pos - test_start_pos

    latents = data.latent_states
    train_latents = latents[: data.train_end]
    train_mean = train_latents.mean(axis=0)
    train_cov = np.cov(train_latents, rowvar=False)
    mah = mahalanobis_matrix(latents[test_slice], train_mean, train_cov)

    vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
    realized_vol = features[vol_cols].mean(axis=1).to_numpy()[test_slice]
    ret_cols = [c for c in features.columns if c.endswith("__log_return")]
    # One-day-ahead realized market return (what the model actually earns)
    log_ret = features[ret_cols].mean(axis=1).to_numpy()
    next_day_ret = np.roll(log_ret[test_slice], -1)[:-1]
    # Pad so every test day has an aligned "subsequent return" (last day = NaN)
    next_day_ret = np.concatenate([next_day_ret, [np.nan]])

    # 3-state HMM regime on test days (train-only fit)
    hmm = fit_hmm(features=features, tickers=data.tickers, train_end=data.train_end, n_states=3, random_state=42)
    agg = _aggregate_features(features, data.tickers)
    test_states = hmm.model.predict(agg[test_slice])

    # Equity exposure per test day for each PPO seed (from preserved checkpoints)
    exposures = np.zeros((len(SEEDS), n_test))
    turnovers = np.zeros((len(SEEDS), n_test))
    for i, seed in enumerate(SEEDS):
        ckpt_path = PROJECT_ROOT / f"data/processed/windows/covid/seed_{seed}/ppo_frozen_latent_policy.zip"
        rl = run_rl_test(ckpt_path, data, CUTOFFS)
        # target_weights has n_assets columns, cash is last
        exposures[i] = rl.target_weights[:, :-1].sum(axis=1)
        turnovers[i] = rl.turnovers

    # HMM equity exposure (3-state hard and soft) for comparison
    def hmm_exposure(soft: bool) -> np.ndarray:
        env, start_index = make_test_environment(data, CUTOFFS)
        policy = HMMPolicy(hmm, features, data.tickers, test_start_pos)
        if soft:
            equity_fracs = np.asarray(_EQUITY_FRACTIONS[3], dtype=np.float64)
            state_eq = np.empty(3, dtype=np.float64)
            for rank_i, state_i in enumerate(hmm.vol_rank):
                state_eq[state_i] = equity_fracs[rank_i]
            result = rollout(env, start_index, lambda obs, step: policy.allocate_soft(obs, step, state_eq))
        else:
            result = rollout(env, start_index, policy)
        return result.target_weights[:, :-1].sum(axis=1)

    hmm_hard_exp = hmm_exposure(False)
    hmm_soft_exp = hmm_exposure(True)

    # Bucket test days by latent-shift quantile
    q33, q66 = np.quantile(mah, [0.33, 0.66])

    mean_ppo_exp = exposures.mean(axis=0)
    high_shift_mask = mah > q66
    low_shift_mask = mah <= q33
    valid_ret = ~np.isnan(next_day_ret)

    print("=" * 100)
    print(f"COVID TEST — PPO vs HMM exposure by latent-shift bucket ({WINDOW})")
    print("=" * 100)
    print(f"  Latent Mahalanobis shift quantiles: q33={q33:.3f}, q66={q66:.3f}")
    print(f"  Mean next-day return: all={next_day_ret[valid_ret].mean():+.5f}, "
          f"low-shift={next_day_ret[valid_ret & low_shift_mask].mean():+.5f}, "
          f"high-shift={next_day_ret[valid_ret & high_shift_mask].mean():+.5f}")
    print()
    print(f"{'Metric':<38} {'Low shift':>12} {'Mid':>12} {'High shift':>12}")
    print("-" * 78)
    buckets = [
        ("PPO mean equity (8 seeds)", mean_ppo_exp),
        ("PPO mean turnover (8 seeds)", turnovers.mean(axis=0)),
        ("HMM 3-state hard equity", hmm_hard_exp),
        ("HMM 3-state soft equity", hmm_soft_exp),
        ("Realized vol (20d)", realized_vol),
    ]
    for label, series in buckets:
        vals = [
            series[low_shift_mask].mean(),
            series[(~low_shift_mask) & (~high_shift_mask)].mean(),
            series[high_shift_mask].mean(),
        ]
        print(f"{label:<38} {vals[0]:>12.4f} {vals[1]:>12.4f} {vals[2]:>12.4f}")

    # Regime-level analysis: for each HMM test state, average PPO exposure, vol, mah, return
    print()
    print("Per-HMM-regime test statistics (3-state):")
    print(f"{'Regime':<8} {'Days':>6} {'PPO equity':>11} {'HMM eq':>8} {'Mean vol':>9} {'Mean mah':>9} {'Next-day ret':>12}")
    for state in range(3):
        mask = test_states == state
        vol_rank = int(np.flatnonzero(hmm.vol_rank == state)[0])
        print(f"{state:<8} {mask.sum():>6} {mean_ppo_exp[mask].mean():>11.4f} "
              f"{hmm_hard_exp[mask].mean():>8.4f} {realized_vol[mask].mean():>9.6f} "
              f"{mah[mask].mean():>9.3f} {next_day_ret[mask].mean():>+12.5f}")

    # Figure: exposure vs latent shift for a few seeds
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    for seed in (13, 37, 29):
        i = SEEDS.index(seed)
        axes[0].plot(test_dates, exposures[i], lw=1.0, label=f"seed {seed}")
    axes[0].plot(test_dates, hmm_hard_exp, lw=2.0, color="black", ls="--", label="HMM 3-state hard")
    axes[0].set_title("COVID test — PPO equity exposure by seed vs HMM")
    axes[0].set_ylabel("Equity exposure")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].plot(test_dates, mah, color="purple", lw=1.0, label="Latent Mahalanobis shift (train ref)")
    axes[1].axhline(q66, color="red", ls=":", lw=0.8, label="q66 (high-shift threshold)")
    axes[1].set_title("COVID test — latent distribution shift from train")
    axes[1].set_ylabel("Mahalanobis distance")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig_path = PROJECT_ROOT / "reports/figures/covid_ppo_latent_shift.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved figure -> {fig_path}")

    # Save machine-readable summary
    out = {
        "window": WINDOW,
        "mahalanobis_shift_quantiles": {"q33": round(float(q33), 4), "q66": round(float(q66), 4)},
        "buckets": {
            "low_shift": {"n_days": int(low_shift_mask.sum())},
            "high_shift": {"n_days": int(high_shift_mask.sum())},
        },
        "next_day_return": {
            "all": round(float(next_day_ret[valid_ret].mean()), 6),
            "low_shift": round(float(next_day_ret[valid_ret & low_shift_mask].mean()), 6),
            "high_shift": round(float(next_day_ret[valid_ret & high_shift_mask].mean()), 6),
        },
        "mean_ppo_equity_by_bucket": {
            "low": round(float(mean_ppo_exp[low_shift_mask].mean()), 4),
            "mid": round(float(mean_ppo_exp[(~low_shift_mask) & (~high_shift_mask)].mean()), 4),
            "high": round(float(mean_ppo_exp[high_shift_mask].mean()), 4),
        },
        "hmm_hard_equity_by_bucket": {
            "low": round(float(hmm_hard_exp[low_shift_mask].mean()), 4),
            "mid": round(float(hmm_hard_exp[(~low_shift_mask) & (~high_shift_mask)].mean()), 4),
            "high": round(float(hmm_hard_exp[high_shift_mask].mean()), 4),
        },
    }
    out_path = PROJECT_ROOT / "data/processed/covid_ppo_latent_failure.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved json -> {out_path}")


if __name__ == "__main__":
    main()