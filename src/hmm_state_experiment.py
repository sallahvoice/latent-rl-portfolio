"""Phase 1 research experiment: HMM state-count comparison on the COVID window.

Runs 2-, 3-, and 4-state Gaussian HMMs, each in hard-decoded (Viterbi) and
soft/posterior-allocation modes, on the *identical* COVID window data, features,
train/validation/test boundaries, and 5 bps transaction costs used in the
existing baselines.  Nothing is changed except n_states and hard-vs-soft
allocation.

For every model this script reports:
  * train observations assigned per state (Viterbi)
  * state mean return / mean realized volatility / diagonal covariance
  * state transition matrix (train fit)
  * train and test state occupancy
  * test Sharpe, cumulative return, Sortino, max drawdown, turnover
  * number and frequency of regime transitions on test
  * percentage of test days per regime
  * whether any state is degenerate (phantom / near-duplicate)

Model-selection diagnostics (AIC / BIC) are computed from the *training split
only* and are never used to retro-fit the test result.

Reproducible from:
    python src/hmm_state_experiment.py --window covid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
    run_buy_and_hold,
)
from env import load_environment_data
from evaluate import compute_all_metrics

PROJECT_ROOT = Path(__file__).parent.parent

WINDOW_PATHS = {
    "covid": {
        "features": PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json",
    },
    "rate_hike": {
        "features": PROJECT_ROOT / "data/processed/windows/rate_hike/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/rate_hike/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/rate_hike/split_cutoffs.json",
    },
    "original": {
        "features": PROJECT_ROOT / "data/processed/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/split_cutoffs.json",
    },
}


def hmm_free_parameters(n_states: int, n_features: int) -> int:
    """Number of free parameters in a diagonal-covariance Gaussian HMM."""
    # initial probs (n-1) + transition matrix n*(n-1) + means n*d + diag covs n*d
    return (n_states - 1) + n_states * (n_states - 1) + 2 * n_states * n_features


def aic_bic_from_train(hmm_result, agg_train: np.ndarray) -> dict[str, float]:
    """AIC/BIC from training split only. Score is train log-likelihood."""
    ll = float(hmm_result.model.score(agg_train))
    k = hmm_free_parameters(hmm_result.n_states, agg_train.shape[1])
    n = len(agg_train)
    return {
        "train_log_likelihood": round(ll, 4),
        "free_parameters": k,
        "aic": round(2.0 * k - 2.0 * ll, 4),
        "bic": round(k * np.log(n) - 2.0 * ll, 4),
    }


def transition_analysis(hmm_result, agg: np.ndarray) -> dict[str, Any]:
    """Decode a sequence and return occupancy + transition statistics."""

    states = hmm_result.model.predict(agg)
    n = hmm_result.n_states
    occupancy = np.bincount(states, minlength=n) / len(states)
    # Count regime switches between consecutive decoded states
    switches = int((np.diff(states) != 0).sum())
    freq = switches / (len(states) - 1)
    return {
        "decoded_states": states.tolist(),
        "occupancy": [round(float(x), 6) for x in occupancy],
        "n_regime_transitions": switches,
        "transition_frequency": round(freq, 6),
    }


def run_one_variant(
    data, features, cutoffs_path, n_states: int, soft: bool
) -> dict[str, Any]:
    """Run a single hard or soft HMM variant and collect all diagnostics."""
    hmm_result = fit_hmm(
        features=features, tickers=data.tickers, train_end=data.train_end,
        n_states=n_states, random_state=42,
    )
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    test_end_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["end"]))) + 1

    agg = _aggregate_features(features, data.tickers)
    agg_train = agg[: data.train_end]
    agg_test = agg[test_start_pos:test_end_pos]

    env, start_index = make_test_environment(data, cutoffs_path)
    policy = HMMPolicy(hmm_result, features, data.tickers, test_start_pos)

    if soft:
        equity_fracs = np.asarray(_EQUITY_FRACTIONS[n_states], dtype=np.float64)
        state_eq = np.empty(n_states, dtype=np.float64)
        for rank_i, state_i in enumerate(hmm_result.vol_rank):
            state_eq[state_i] = equity_fracs[rank_i]
        result = rollout(env, start_index, lambda obs, step: policy.allocate_soft(obs, step, state_eq))
    else:
        result = rollout(env, start_index, policy)

    metrics = compute_all_metrics(result, f"HMM {n_states}-state {'soft' if soft else 'hard'}")

    summary = hmm_result.state_summary()
    vol_rank = hmm_result.vol_rank
    means = hmm_result.state_means
    covs = hmm_result.state_covariances
    transmat = hmm_result.model.transmat_

    state_details = []
    for rank_i in range(n_states):
        state_i = int(vol_rank[rank_i])
        state_details.append({
            "vol_rank": rank_i,
            "original_state_index": state_i,
            "mean_log_return": round(float(means[state_i, 0]), 8),
            "mean_realized_vol": round(float(means[state_i, 1]), 8),
            "diag_covariance": [round(float(c), 8) for c in np.diag(covs[state_i])],
            "equity_fraction": round(float(hmm_result.equity_fractions[state_i]), 4),
            "train_days_assigned": int(hmm_result.state_counts_train[state_i]),
        })

    test_seq = transition_analysis(hmm_result, agg_test)

    return {
        "n_states": n_states,
        "mode": "soft" if soft else "hard",
        "state_details": state_details,
        "transition_matrix": [[round(float(x), 6) for x in row] for row in transmat],
        "train_occupancy": [round(float(c) / len(agg_train), 6) for c in hmm_result.state_counts_train],
        "test_occupancy": test_seq["occupancy"],
        "test_transitions": test_seq["n_regime_transitions"],
        "test_transition_frequency": test_seq["transition_frequency"],
        "test_decoded_states": test_seq["decoded_states"],
        "metrics": metrics,
        "aic_bic": aic_bic_from_train(hmm_result, agg_train),
        "degenerate_warning": summary["states_degenerate_warning"],
        "phantom_states": summary["zero_train_assignment_states"],
        "min_pairwise_vol_diff": summary["min_pairwise_vol_diff"],
    }


def run_window(window_name: str) -> dict[str, Any]:

    paths = WINDOW_PATHS[window_name]
    data = load_environment_data(paths["features"], paths["latents"], paths["cutoffs"])
    features = pd.read_parquet(paths["features"])

    bh = run_buy_and_hold(data, paths["cutoffs"])
    bh_metrics = compute_all_metrics(bh, "Buy & Hold")

    variants = {}
    for n_states in (2, 3, 4):
        for soft in (False, True):
            key = f"hmm_{n_states}state_{'soft' if soft else 'hard'}"
            print(f"[{window_name}] Running {key}...", flush=True)
            variants[key] = run_one_variant(
                data, features, paths["cutoffs"], n_states, soft
            )

    result = {
        "window": window_name,
        "buy_and_hold": bh_metrics,
        "variants": variants,
    }
    output_path = PROJECT_ROOT / f"data/processed/{window_name}_hmm_state_experiment.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {output_path}")
    return result


def print_summary(result: dict[str, Any]) -> None:

    bh = result["buy_and_hold"]
    print("\n" + "=" * 100)
    print(f"HMM STATE-COUNT EXPERIMENT — {result['window'].upper()} window")
    print("=" * 100)
    print(f"Buy & Hold: Sharpe={bh['annualized_sharpe']:+.4f}, "
          f"CumRet={bh['cumulative_return']:+.4%}, MaxDD={bh['max_drawdown']:.4f}")

    header = (f"{'Variant':<20} {'Sharpe':>8} {'CumRet':>9} {'Sortino':>8} "
              f"{'MaxDD':>8} {'Turnover':>8} {'Trans':>6} {'AIC':>10} {'BIC':>10}")
    print(header)
    print("-" * len(header))
    for key, v in result["variants"].items():
        m = v["metrics"]
        ab = v["aic_bic"]
        print(f"{key:<20} {m['annualized_sharpe']:>+8.4f} {m['cumulative_return']:>+9.4%} "
              f"{m['annualized_sortino'] if m['annualized_sortino'] is not None else float('nan'):>8.3f} "
              f"{m['max_drawdown']:>8.4f} {m['mean_daily_turnover']:>8.4f} "
              f"{v['test_transitions']:>6} {ab['aic']:>10.1f} {ab['bic']:>10.1f}")

    # Detailed state diagnostics per variant
    for key, v in result["variants"].items():
        print("\n" + "-" * 100)
        print(f"### {key}")
        print("  States (vol-rank ascending):")
        for sd in v["state_details"]:
            print(f"    vol_rank {sd['vol_rank']} (orig state {sd['original_state_index']}): "
                  f"mean_ret={sd['mean_log_return']:+.6f}, mean_vol={sd['mean_realized_vol']:.6f}, "
                  f"diag_cov={sd['diag_covariance']}, equity={sd['equity_fraction']:.2f}, "
                  f"train_days={sd['train_days_assigned']}")
        print(f"  Transition matrix:")
        for row in v["transition_matrix"]:
            print(f"    {[f'{x:.4f}' for x in row]}")
        print(f"  Train occupancy: {v['train_occupancy']}")
        print(f"  Test occupancy:  {v['test_occupancy']}")
        print(f"  Test regime transitions: {v['test_transitions']} "
              f"(freq={v['test_transition_frequency']:.4f})")
        print(f"  AIC={v['aic_bic']['aic']:.1f}, BIC={v['aic_bic']['bic']:.1f}, "
              f"train_LL={v['aic_bic']['train_log_likelihood']:.2f}")
        if v["degenerate_warning"]:
            print(f"  *** DEGENERATE WARNING: phantom_states={v['phantom_states']}, "
                  f"min_pairwise_vol_diff={v['min_pairwise_vol_diff']} ***")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=list(WINDOW_PATHS.keys()), default="covid")
    args = parser.parse_args()
    result = run_window(args.window)
    print_summary(result)


if __name__ == "__main__":
    main()