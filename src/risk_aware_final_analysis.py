"""FINAL EXPERIMENT analysis: baseline PPO vs risk-aware PPO (drawdown penalty).

Reuses the frozen-baseline evaluation infrastructure to answer one question:
did explicit risk-aware reward shaping cause PPO to de-risk during the unseen
adverse (COVID) regime?

Produces data/processed/windows/covid_risk_aware/final_analysis.json plus
figures under reports/figures/risk_aware/.  No training is performed here and
no baseline artifact is modified.

Usage:
    python src/risk_aware_final_analysis.py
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

from baselines import (
    BuyAndHoldPolicy,
    RolloutResult,
    fit_hmm,
    make_test_environment,
    rollout,
)
from bootstrap_comparison import moving_block_paired_bootstrap, paired_sharpe_from_daily
from env import load_environment_data
from evaluate import annualized_sharpe, cumulative_return, compute_all_metrics, max_drawdown, run_rl_test

PROJECT_ROOT = Path(__file__).parent.parent
BASELINE_DIR = PROJECT_ROOT / "data/processed/windows/covid"
RISK_AWARE_DIR = PROJECT_ROOT / "data/processed/windows/covid_risk_aware"
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]


def mahalanobis_matrix(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv_cov = np.linalg.pinv(cov)
    diff = points - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))


def strategy_metrics(result: RolloutResult) -> dict:
    """Full metric set including exposure behaviour."""
    r = result.net_returns
    equity_exposure = result.target_weights[:, :-1].sum(axis=1)
    # Strategy's own drawdown series (fraction below running peak).
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[:-1]
    in_dd = np.concatenate(([1.0], wealth))[:-1] < peak  # underwater before today's move
    dd_depth = np.where(peak > 0, (peak - np.concatenate(([1.0], wealth))[:-1]) / peak, 0.0)

    # Worst market days: bottom-decile next-day equal-weight market return.
    return {
        **compute_all_metrics(result, "strategy"),
        "mean_equity_exposure": round(float(equity_exposure.mean()), 6),
        "min_equity_exposure": round(float(equity_exposure.min()), 6),
        "max_equity_exposure": round(float(equity_exposure.max()), 6),
        "exposure_in_own_drawdown_days": round(float(equity_exposure[in_dd].mean()), 6),
        "n_in_drawdown_days": int(in_dd.sum()),
        "exposure_worst_decile_market_days": None,  # filled by caller
        "std_equity_exposure": round(float(equity_exposure.std()), 6),
    }


def main() -> None:
    data = load_environment_data(
        BASELINE_DIR / "market_features.parquet",
        BASELINE_DIR / "latent_states.parquet",
        BASELINE_DIR / "split_cutoffs.json",
    )
    features = pd.read_parquet(BASELINE_DIR / "market_features.parquet")
    cutoffs_path = BASELINE_DIR / "split_cutoffs.json"
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    test_end_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["end"]))) + 1
    n_test = test_end_pos - test_start_pos
    test_dates = data.dates[test_start_pos:test_end_pos]

    # ------------------------------------------------------------------ rollouts
    print("Rolling out strategies on the COVID test window...")
    variants: dict[str, dict[int, RolloutResult]] = {"baseline_ppo": {}, "risk_aware_ppo": {}}
    for seed in SEEDS:
        base_ckpt = BASELINE_DIR / f"seed_{seed}/ppo_frozen_latent_policy.zip"
        ra_ckpt = RISK_AWARE_DIR / f"seed_{seed}/ppo_frozen_latent_policy.zip"
        variants["baseline_ppo"][seed] = run_rl_test(base_ckpt, data, cutoffs_path)
        variants["risk_aware_ppo"][seed] = run_rl_test(ra_ckpt, data, cutoffs_path)
        print(f"  seed {seed}: done")

    bh_env, bh_start = make_test_environment(data, cutoffs_path)
    bh_result = rollout(bh_env, bh_start, BuyAndHoldPolicy(bh_env))

    hmm2 = fit_hmm(features, data.tickers, data.train_end, n_states=2, random_state=42)
    hmm_env, hmm_start = make_test_environment(data, cutoffs_path)
    agg_all = features.pipe(lambda f: None) if False else None
    from baselines import _aggregate_features

    agg_all = _aggregate_features(features, data.tickers)

    class _HMMHard:
        def __init__(self, hmm_result, start_index: int):
            self._hmm = hmm_result
            self._agg = agg_all[start_index:]
            self._n = len(data.tickers) + 1

        def __call__(self, observation, step):
            state = int(self._hmm.model.predict(self._agg[step : step + 1])[-1])
            eq = float(self._hmm.equity_fractions[state])
            action = np.zeros(self._n)
            action[: self._n - 1] = eq / (self._n - 1)
            action[-1] = 1.0 - eq
            return action

    hmm2_result = rollout(hmm_env, hmm_start, _HMMHard(hmm2, hmm_start))

    # Market context for bucketing ---------------------------------------------
    ret_cols = [c for c in features.columns if c.endswith("__log_return")]
    mkt_log_ret = features[ret_cols].mean(axis=1).to_numpy()
    next_day_mkt_ret = np.concatenate([np.roll(mkt_log_ret[test_slice := slice(test_start_pos, test_end_pos)], -1)[:-1], [np.nan]])

    vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
    realized_vol = features[vol_cols].mean(axis=1).to_numpy()[test_slice]

    latents = data.latent_states
    train_latents = latents[: data.train_end]
    mah = mahalanobis_matrix(latents[test_slice], train_latents.mean(axis=0), np.cov(train_latents, rowvar=False))
    q33, q66 = np.quantile(mah, [0.33, 0.66])
    low_shift, high_shift = mah <= q33, mah > q66
    mid_shift = ~low_shift & ~high_shift
    v33, v66 = np.quantile(realized_vol, [0.33, 0.66])
    low_vol, high_vol = realized_vol <= v33, realized_vol > v66
    mid_vol = ~low_vol & ~high_vol

    worst_days = pd.Series(next_day_mkt_ret).quantile(0.10)
    worst_mask = next_day_mkt_ret <= worst_days

    def ensemble(rolls: dict[int, RolloutResult]) -> np.ndarray:
        stacked = np.stack([rolls[s].net_returns for s in SEEDS])
        return stacked.mean(axis=0)

    def exposure_matrix(rolls: dict[int, RolloutResult]) -> np.ndarray:
        return np.stack([rolls[s].target_weights[:, :-1].sum(axis=1) for s in SEEDS])

    analysis: dict = {
        "window": {
            "start": str(test_dates[0].date()), "end": str(test_dates[-1].date()), "n_days": n_test,
        },
        "config": {
            "reward_baseline": "net_return - 0.05*turnover",
            "reward_risk_aware": "net_return - 0.05*turnover - 0.1*drawdown",
            "alpha": 0.1,
            "seeds": SEEDS,
        },
        "per_seed": {},
        "ensembles": {},
        "buckets": {},
        "bootstrap": {},
        "validation": {},
    }

    # ------------------------------------------------------------------ per-seed
    for name, rolls in variants.items():
        rows = []
        for seed in SEEDS:
            m = strategy_metrics(rolls[seed])
            m["strategy"] = f"{name}_seed_{seed}"
            m["exposure_worst_decile_market_days"] = round(
                float(rolls[seed].target_weights[:, :-1].sum(axis=1)[worst_mask & ~np.isnan(next_day_mkt_ret)].mean()), 6
            )
            rows.append({k: m[k] for k in (
                "strategy", "annualized_sharpe", "cumulative_return", "max_drawdown",
                "mean_daily_turnover", "mean_equity_exposure", "min_equity_exposure",
                "max_equity_exposure", "std_equity_exposure", "exposure_in_own_drawdown_days",
                "exposure_worst_decile_market_days", "n_in_drawdown_days",
            )})
        frame = pd.DataFrame(rows)
        numeric = frame.drop(columns=["strategy"])
        analysis["per_seed"][name] = {
            "rows": rows,
            "mean": {k: round(float(numeric[k].mean()), 6) for k in numeric.columns},
            "std": {k: round(float(numeric[k].std(ddof=1)), 6) for k in numeric.columns},
        }
        print(f"\n{name} per-seed table:")
        print(frame.to_string(index=False))

    # ------------------------------------------------------------------ ensembles
    ens_returns = {
        "baseline_ppo": ensemble(variants["baseline_ppo"]),
        "risk_aware_ppo": ensemble(variants["risk_aware_ppo"]),
        "hmm_2state": hmm2_result.net_returns,
        "buy_and_hold": bh_result.net_returns,
    }
    for name, r in ens_returns.items():
        analysis["ensembles"][name] = {
            "annualized_sharpe": round(annualized_sharpe(r), 6),
            "cumulative_return": round(cumulative_return(r), 6),
            "max_drawdown": round(max_drawdown(r), 6),
            "mean_daily_turnover": round(float(np.mean(
                variants[name][SEEDS[0]].turnovers if name in variants else
                (hmm2_result.turnovers if name == "hmm_2state" else bh_result.turnovers)
            )), 6),
        }

    # ------------------------------------------------------------------ buckets
    for name, rolls in variants.items():
        exp_mean = exposure_matrix(rolls).mean(axis=0)
        turn_mean = np.stack([rolls[s].turnovers for s in SEEDS]).mean(axis=0)
        analysis["buckets"][name] = {
            "equity_by_latent_shift": {
                "low": round(float(exp_mean[low_shift].mean()), 4),
                "mid": round(float(exp_mean[mid_shift].mean()), 4),
                "high": round(float(exp_mean[high_shift].mean()), 4),
            },
            "equity_by_vol_bucket": {
                "low": round(float(exp_mean[low_vol].mean()), 4),
                "mid": round(float(exp_mean[mid_vol].mean()), 4),
                "high": round(float(exp_mean[high_vol].mean()), 4),
            },
            "equity_on_worst_decile_market_days": round(float(exp_mean[worst_mask & ~np.isnan(next_day_mkt_ret)].mean()), 4),
            "turnover_by_latent_shift": {
                "low": round(float(turn_mean[low_shift].mean()), 4),
                "mid": round(float(turn_mean[mid_shift].mean()), 4),
                "high": round(float(turn_mean[high_shift].mean()), 4),
            },
        }
    bh_exp = bh_result.target_weights[:, :-1].sum(axis=1)
    analysis["buckets"]["buy_and_hold"] = {
        "equity_by_latent_shift": {
            "low": round(float(bh_exp[low_shift].mean()), 4),
            "mid": round(float(bh_exp[mid_shift].mean()), 4),
            "high": round(float(bh_exp[high_shift].mean()), 4),
        },
    }

    # ------------------------------------------------------------------ bootstrap
    pairs = [
        ("risk_aware_ppo vs baseline_ppo", "risk_aware_ppo", "baseline_ppo"),
        ("risk_aware_ppo vs HMM2", "risk_aware_ppo", "hmm_2state"),
        ("risk_aware_ppo vs Buy-and-Hold", "risk_aware_ppo", "buy_and_hold"),
        ("baseline_ppo vs HMM2", "baseline_ppo", "hmm_2state"),
        ("baseline_ppo vs Buy-and-Hold", "baseline_ppo", "buy_and_hold"),
    ]
    for label, key_a, key_b in pairs:
        diff = ens_returns[key_a] - ens_returns[key_b]
        mb = moving_block_paired_bootstrap(diff)
        sh = paired_sharpe_from_daily(diff)
        analysis["bootstrap"][label] = {
            **mb,
            "sharpe_A": analysis["ensembles"][key_a]["annualized_sharpe"],
            "sharpe_B": analysis["ensembles"][key_b]["annualized_sharpe"],
            "sharpe_diff": sh["annualized_sharpe_diff"],
        }
        print(f"\n{label}: mean daily diff={mb['observed_mean_daily_diff']:+.6f} "
              f"CI={mb['bootstrap_ci_95']} p={mb['bootstrap_p_value_two_sided']:.4f}")

    # ------------------------------------------------------------------ validation
    for name, root in (("baseline_ppo", BASELINE_DIR), ("risk_aware_ppo", RISK_AWARE_DIR)):
        rows = []
        for seed in SEEDS:
            diag = json.loads((root / f"seed_{seed}/ppo_validation_diagnostics.json").read_text())
            roll = pd.read_csv(root / f"seed_{seed}/ppo_validation_rollout.csv")
            rows.append({
                "seed": seed,
                "selected_val_sharpe": round(diag["selected_validation_sharpe"], 6),
                "val_cumulative_return": round(cumulative_return(roll["net_return"].to_numpy()), 6),
                "val_max_drawdown": round(max_drawdown(roll["net_return"].to_numpy()), 6),
                "selected_checkpoint_timestep": diag["selected_checkpoint_timestep"],
            })
        frame = pd.DataFrame(rows).set_index("seed")
        analysis["validation"][name] = {
            "rows": rows,
            "mean": {k: round(float(frame[k].mean()), 6) for k in frame.columns},
            "std": {k: round(float(frame[k].std(ddof=1)), 6) for k in frame.columns},
        }

    # ------------------------------------------------------------------ figures
    fig_dir = PROJECT_ROOT / "reports/figures/risk_aware"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(3)
    width = 0.28
    for i, (name, color) in enumerate([("baseline_ppo", "#1f77b4"), ("risk_aware_ppo", "#d62728")]):
        b = analysis["buckets"][name]["equity_by_latent_shift"]
        axes[0].bar(x + (i - 0.5) * width, [b["low"], b["mid"], b["high"]], width, label=name, color=color)
        v = analysis["buckets"][name]["equity_by_vol_bucket"]
        axes[1].bar(x + (i - 0.5) * width, [v["low"], v["mid"], v["high"]], width, label=name, color=color)
    for ax, title in zip(axes, ["Equity exposure by latent-shift bucket", "Equity exposure by volatility bucket"]):
        ax.set_xticks(x, ["low", "mid", "high"])
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "exposure_buckets.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    wealth_base = np.cumprod(1.0 + ens_returns["baseline_ppo"])
    wealth_ra = np.cumprod(1.0 + ens_returns["risk_aware_ppo"])
    wealth_bh = np.cumprod(1.0 + ens_returns["buy_and_hold"])
    ax.plot(test_dates, wealth_base, label="Baseline PPO ensemble", lw=1.4)
    ax.plot(test_dates, wealth_ra, label="Risk-aware PPO ensemble", lw=1.4)
    ax.plot(test_dates, wealth_bh, label="Buy-and-Hold", lw=1.2, ls="--", color="grey")
    ax.set_title("COVID test window — ensemble equity curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_dir / "ensemble_equity_curves.png", dpi=150)
    plt.close(fig)

    out_path = RISK_AWARE_DIR / "final_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved analysis -> {out_path}")
    print(f"Saved figures  -> {fig_dir}")


if __name__ == "__main__":
    main()
