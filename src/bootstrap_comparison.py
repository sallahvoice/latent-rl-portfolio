"""Moving-block bootstrap: PPO vs HMM 2-state vs B&H on the COVID test window.

Reconstructs per-day net returns by running saved PPO checkpoints and baseline
policies through the same test environment. No retraining is performed.

Compares three pairs per variant:
  PPO ensemble vs HMM 2-state (hard)
  PPO ensemble vs Buy-and-Hold
  HMM 2-state (hard) vs Buy-and-Hold

Usage:
    python src/bootstrap_comparison.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import (
    BuyAndHoldPolicy,
    RolloutResult,
    fit_hmm,
    make_test_environment,
    rollout,
)
from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import EnsemblePolicy

VARIANT_DIRS = {
    "short_history": Path("data/processed/windows/covid"),
    "long_normal": Path("data/processed/windows/crisis_exposure/B_covid"),
}
N_BOOT = 10_000
BLOCK_SIZE = 5
TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Moving-block bootstrap on paired daily return differences
# ---------------------------------------------------------------------------

def moving_block_paired_bootstrap(
    diff_returns: np.ndarray,
    n_boot: int = N_BOOT,
    block_size: int = BLOCK_SIZE,
    seed: int = 42,
) -> dict:
    """Bootstrap the mean of a paired daily return difference series.

    Returns dict with mean_diff, std_diff, CI bounds, and two-sided p-value.
    """
    r = np.asarray(diff_returns, dtype=np.float64)
    n = len(r)
    if n < block_size:
        raise ValueError(f"n={n} < block_size={block_size}")

    rng = np.random.default_rng(seed)
    max_start = n - block_size + 1
    n_blocks = int(np.ceil(n / block_size))

    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        boot_means[i] = r[indices].mean()

    obs_mean = float(r.mean())
    obs_std = float(r.std(ddof=1))
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    # two-sided p-value: fraction of bootstrap distribution on the wrong side of zero
    p_pos = float(np.mean(boot_means <= 0))
    p_neg = float(np.mean(boot_means >= 0))
    p_two_sided = 2.0 * min(p_pos, p_neg)
    significant = bool(p_two_sided < 0.05)

    return {
        "observed_mean_daily_diff": round(obs_mean, 8),
        "observed_std_daily_diff": round(obs_std, 6),
        "bootstrap_ci_95": [round(ci_lo, 8), round(ci_hi, 8)],
        "bootstrap_p_value_two_sided": round(p_two_sided, 6),
        "significant_at_5pct": significant,
        "n_test_days": n,
    }


def paired_sharpe_from_daily(daily_diff: np.ndarray) -> dict:
    """Annualized Sharpe of the paired difference series."""
    m = float(daily_diff.mean())
    s = float(daily_diff.std(ddof=1))
    sharpe = float(np.sqrt(TRADING_DAYS) * m / s) if s > 1e-12 else 0.0
    return {
        "mean_daily_diff": round(m, 8),
        "annualized_sharpe_diff": round(sharpe, 6),
    }


# ---------------------------------------------------------------------------
# Collect per-day net returns for all strategies
# ---------------------------------------------------------------------------

def collect_returns(variant_dir: Path) -> dict:
    """Run all strategies on the test window and return per-day net returns."""
    features_path = variant_dir / "market_features.parquet"
    cutoffs_path = variant_dir / "split_cutoffs.json"
    latent_path = variant_dir / "latent_states.parquet"
    ms_path = variant_dir / "multiseed_results.json"

    data = load_environment_data(features_path, latent_path, cutoffs_path)
    features = pd.read_parquet(features_path)
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))

    results: dict[str, np.ndarray] = {}

    # --- Buy-and-Hold ---
    bh_env, bh_start = make_test_environment(data, cutoffs_path)
    bh = rollout(bh_env, bh_start, BuyAndHoldPolicy(bh_env))
    results["buy_and_hold"] = bh.net_returns
    test_dates = bh.dates

    # --- HMM 2-state (hard allocation) ---
    hmm2 = fit_hmm(features, data.tickers, data.train_end, n_states=2, random_state=42)
    hmm_env, hmm_start = make_test_environment(data, cutoffs_path)
    hmm2_policy_env, _ = make_test_environment(data, cutoffs_path)
    test_start_pos_hmm = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    pol = _HMMPolicyHard(hmm2, features, data.tickers, test_start_pos_hmm)
    hmm2_res = rollout(hmm_env, hmm_start, pol)
    results["hmm_2state"] = hmm2_res.net_returns

    # --- Per-seed PPO ---
    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    per_seed_returns = []
    for r in ms["results"]:
        ckpt = Path(r["checkpoint_path"])
        if not ckpt.is_file() or ckpt.stat().st_size < 100:
            print(f"  [SKIP] seed {r['seed']}: checkpoint missing or corrupt ({ckpt})")
            continue
        try:
            roll = run_rl_test(ckpt, data, cutoffs_path)
        except Exception as e:
            print(f"  [SKIP] seed {r['seed']}: {e}")
            continue
        per_seed_returns.append(roll.net_returns)
        results[f"ppo_seed_{r['seed']}"] = roll.net_returns

    # --- PPO ensemble (mean of per-seed daily returns) ---
    if per_seed_returns:
        min_len = min(len(x) for x in per_seed_returns)
        stacked = np.stack([x[:min_len] for x in per_seed_returns], axis=0)
        results["ppo_ensemble"] = stacked.mean(axis=0)

    results["test_dates"] = np.array(test_dates[:min_len] if per_seed_returns else test_dates)
    return results


class _HMMPolicyHard:
    """Hard-allocation HMM policy (from baselines)."""

    def __init__(self, hmm_result, features, tickers, start_index):
        self._hmm = hmm_result
        self._n_assets = len(tickers) + 1
        from baselines import _aggregate_features
        agg_all = _aggregate_features(features, tickers)
        self._agg_test = agg_all[start_index:]

    def __call__(self, observation, step):
        agg_row = self._agg_test[step: step + 1]
        decoded = self._hmm.model.predict(agg_row)
        state = int(decoded[-1])
        eq_frac = float(self._hmm.equity_fractions[state])
        action = np.zeros(self._n_assets, dtype=np.float64)
        if eq_frac > 0.0:
            action[: self._n_assets - 1] = eq_frac / (self._n_assets - 1)
        action[-1] = 1.0 - eq_frac
        return action


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse_variant(name: str, returns: dict) -> dict:
    """Compute bootstrap comparison for one variant."""
    pairs = [
        ("PPO ensemble vs HMM 2-state", "ppo_ensemble", "hmm_2state"),
        ("PPO ensemble vs Buy-and-Hold", "ppo_ensemble", "buy_and_hold"),
        ("HMM 2-state vs Buy-and-Hold", "hmm_2state", "buy_and_hold"),
    ]
    out: dict = {}
    out["n_test_days"] = int(len(returns["buy_and_hold"]))
    out["test_dates_first"] = str(returns["test_dates"][0])
    out["test_dates_last"] = str(returns["test_dates"][-1])

    for label, key_a, key_b in pairs:
        if key_a not in returns or key_b not in returns:
            out[label] = {"error": f"missing {key_a} or {key_b}"}
            continue
        ra = returns[key_a]
        rb = returns[key_b]
        n = min(len(ra), len(rb))
        diff = ra[:n] - rb[:n]
        mb = moving_block_paired_bootstrap(diff)
        sh = paired_sharpe_from_daily(diff)
        # Individual strategy summaries
        ma = compute_all_metrics(RolloutResult(dates=[""]*n, net_returns=ra[:n], turnovers=np.zeros(n), target_weights=np.zeros((n,1))), f"A")
        mb_ = compute_all_metrics(RolloutResult(dates=[""]*n, net_returns=rb[:n], turnovers=np.zeros(n), target_weights=np.zeros((n,1))), f"B")
        out[label] = {
            **mb,
            "strategy_A_sharpe": round(float(ma["annualized_sharpe"]), 4),
            "strategy_B_sharpe": round(float(mb_["annualized_sharpe"]), 4),
            "sharpe_diff": sh["annualized_sharpe_diff"],
            "strategy_A_cumret": round(float(ma["cumulative_return"]), 4),
            "strategy_B_cumret": round(float(mb_["cumulative_return"]), 4),
        }
    return out


def main():
    all_results: dict = {}
    for variant_name, variant_dir in VARIANT_DIRS.items():
        print(f"\n{'='*60}")
        print(f"  {variant_name}  ({variant_dir})")
        print(f"{'='*60}")
        if not variant_dir.exists():
            print(f"  SKIP: directory not found")
            all_results[variant_name] = {"error": "directory not found"}
            continue
        ret = collect_returns(variant_dir)
        n_days = len(ret["buy_and_hold"])
        print(f"  Test days: {n_days}")
        print(f"  Strategies: {[k for k in ret if not k.startswith('test_')]}")
        analysis = analyse_variant(variant_name, ret)
        all_results[variant_name] = analysis

        for label, data in analysis.items():
            if label.startswith("n_test") or label.startswith("test_dates"):
                continue
            if isinstance(data, dict) and "bootstrap_ci_95" in data:
                sig = "***" if data["significant_at_5pct"] else "   "
                print(f"\n  {label}")
                print(f"    A Sharpe: {data['strategy_A_sharpe']:.4f}  |  B Sharpe: {data['strategy_B_sharpe']:.4f}  |  diff Sharpe: {data['sharpe_diff']:.4f}")
                print(f"    A cumret: {data['strategy_A_cumret']:+.2%}  |  B cumret: {data['strategy_B_cumret']:+.2%}")
                print(f"    Mean daily diff: {data['observed_mean_daily_diff']:.6f}  |  Std: {data['observed_std_daily_diff']:.6f}")
                print(f"    95% CI: [{data['bootstrap_ci_95'][0]:.6f}, {data['bootstrap_ci_95'][1]:.6f}]")
                print(f"    p-value: {data['bootstrap_p_value_two_sided']:.4f}  {sig}")

    out_path = Path("data/processed/bootstrap_comparison_results.json")
    out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\n\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
