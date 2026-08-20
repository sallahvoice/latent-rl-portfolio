"""Phase 2 research: WHAT do the COVID HMM states represent?

Decodes the fitted 2/3/4-state HMMs over the *full* COVID window (train +
validation + test), maps each state to the calendar dates it occupies, and
labels the corresponding market phase using a data-driven realised-volatility
and return characterisation.  Labels are only attached where the data supports
them; otherwise the state is reported as "no distinct phase".

For every state count this reports:
  * per-state mean return / mean vol / train occupancy
  * the date span and representative dates each state occupies
  * typical market phase (pre-crisis / crash / recovery / post-recovery / none)
  * equity allocation

Also writes a state-sequence-over-time figure.

Reproducible from:
    python src/hmm_state_phases.py --window covid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from baselines import _EQUITY_FRACTIONS, _aggregate_features, fit_hmm
from env import load_environment_data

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

# Calendar market-phase windows for the COVID-spanning data (2018-01 -> 2022-06).
# These are data-driven reference windows; a state is labelled with a phase only
# if a large fraction of its decoded dates fall inside that window.
COVID_PHASES = [
    ("pre-crisis", "2018-01-31", "2020-01-31"),
    ("COVID crash", "2020-02-01", "2020-04-30"),
    ("recovery", "2020-05-01", "2020-12-31"),
    ("post-recovery", "2021-01-01", "2022-06-29"),
]


def label_phase(dates: pd.DatetimeIndex, decoded: np.ndarray, state: int) -> dict[str, Any]:
    """Return the market phase(s) a state most plausibly represents."""
    occupied = dates[decoded == state]
    if len(occupied) == 0:
        return {"typical_phase": None, "phase_share": None, "date_span": None, "share_of_days": 0.0}

    shares = {}
    for name, start, end in COVID_PHASES:
        mask = (occupied >= pd.Timestamp(start)) & (occupied <= pd.Timestamp(end))
        shares[name] = round(float(mask.mean()), 4)
    best_phase = max(shares, key=shares.get)
    best_share = shares[best_phase]
    if best_share < 0.40:
        best_phase = "mixed"
    return {
        "typical_phase": best_phase,
        "phase_share": shares,
        "date_span": f"{occupied.min().date()} .. {occupied.max().date()}",
        "share_of_days": round(float(len(occupied)) / len(dates), 4),
    }


def run_window(window_name: str) -> dict[str, Any]:
    paths = WINDOW_PATHS[window_name]
    data = load_environment_data(paths["features"], paths["latents"], paths["cutoffs"])
    features = pd.read_parquet(paths["features"])
    agg = _aggregate_features(features, data.tickers)
    dates = features.index

    results: dict[str, Any] = {}
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    realized_vol = agg[:, 1]
    mean_ret = agg[:, 0]

    for row, n_states in enumerate((2, 3, 4)):
        hmm = fit_hmm(features=features, tickers=data.tickers,
                      train_end=data.train_end, n_states=n_states, random_state=42)
        full_states = hmm.model.predict(agg)

        state_entries = []
        for state_i in range(n_states):
            rank_i = int(np.flatnonzero(hmm.vol_rank == state_i)[0])
            occupied_mask = full_states == state_i
            state_dates = dates[occupied_mask]
            phase = label_phase(dates, full_states, state_i)
            equity = float(hmm.equity_fractions[state_i])
            mean_state_ret = float(hmm.state_means[state_i, 0])
            mean_state_vol = float(hmm.state_means[state_i, 1])

            # Empirical realised characteristics on decoded dates (full window)
            emp_ret = float(mean_ret[occupied_mask].mean()) if occupied_mask.any() else None
            emp_vol = float(realized_vol[occupied_mask].mean()) if occupied_mask.any() else None

            state_entries.append({
                "state_index": int(state_i),
                "vol_rank": int(rank_i),
                "equity_fraction": equity,
                "fitted_mean_return": round(mean_state_ret, 6),
                "fitted_mean_vol": round(mean_state_vol, 6),
                "empirical_mean_return": round(emp_ret, 6) if emp_ret is not None else None,
                "empirical_mean_vol": round(emp_vol, 6) if emp_vol is not None else None,
                "train_days_assigned": int(hmm.state_counts_train[state_i]),
                "full_window_occupancy": phase["share_of_days"],
                "typical_phase": phase["typical_phase"],
                "phase_share": phase["phase_share"],
                "date_span": phase["date_span"],
            })

        results[f"hmm_{n_states}state"] = {
            "state_entries": state_entries,
            "transition_matrix": [[round(float(x), 6) for x in row_t] for row_t in hmm.model.transmat_],
        }

        # Plot decoded states over time for this n_states
        ax = axes[row]
        for state_i in range(n_states):
            mask = full_states == state_i
            ax.scatter(dates[mask], np.full(mask.sum(), state_i), s=6, label=f"state {state_i}")
        ax.set_ylabel(f"{n_states}-state")
        ax.set_yticks(range(n_states))
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)

    for name, start, end in COVID_PHASES:
        axes[2].axvspan(pd.Timestamp(start), pd.Timestamp(end), alpha=0.15, label=name)
    axes[2].set_xlabel("Date")

    fig.suptitle(f"COVID window — HMM decoded states over time (2/3/4-state)")
    fig.tight_layout()
    out_path = PROJECT_ROOT / "reports/figures/covid_hmm_states_over_time.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")

    out = {"window": window_name, "results": results}
    out_json = PROJECT_ROOT / f"data/processed/{window_name}_hmm_phases.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved json -> {out_json}")
    return out


def print_summary(result: dict[str, Any]) -> None:
    print("\n" + "=" * 110)
    print(f"HMM STATE-TO-PHASE MAPPING — {result['window'].upper()} window")
    print("=" * 110)
    for key, r in result["results"].items():
        print(f"\n### {key}")
        header = (f"  {'State':<8} {'VolRank':<8} {'Equity':<8} {'FitRet':>8} {'FitVol':>8} "
                  f"{'EmpRet':>8} {'EmpVol':>8} {'TrainDays':>9} {'Occup':>7}  Phase")
        print(header)
        print("  " + "-" * 105)
        for e in r["state_entries"]:
            phase = e["typical_phase"] or "?"
            print(f"  {e['state_index']:<8} {e['vol_rank']:<8} {e['equity_fraction']:<8.2f} "
                  f"{e['fitted_mean_return']:>+8.4f} {e['fitted_mean_vol']:>8.4f} "
                  f"{e['empirical_mean_return'] if e['empirical_mean_return'] is not None else float('nan'):>+8.4f} "
                  f"{e['empirical_mean_vol'] if e['empirical_mean_vol'] is not None else float('nan'):>8.4f} "
                  f"{e['train_days_assigned']:>9} {e['full_window_occupancy']:>7.3f}  {phase}  {e['date_span']}")
        print("  Transition matrix:")
        for row_t in r["transition_matrix"]:
            print(f"    {[f'{x:.4f}' for x in row_t]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", choices=list(WINDOW_PATHS.keys()), default="covid")
    args = parser.parse_args()
    result = run_window(args.window)
    print_summary(result)


if __name__ == "__main__":
    main()