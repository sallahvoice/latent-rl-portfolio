"""Extended evaluation window robustness check.

Evaluates the three frozen strategies (RL λ=0.05 seed-17, HMM regime, Buy-and-Hold)
on two windows side-by-side:

  (a) Original test window: 2017-05-15 to 2018-02-07 (186 days)
  (b) Extended window:      2016-08-17 to 2018-02-07 (372 days, val+test)

No retraining.  Uses the already-trained, already-frozen artifacts:
  - RL:  data/processed/lambda_0.05/ppo_frozen_latent_policy.zip  (seed 17)
  - HMM: fit on train split only (train_end=867), identical params as before
  - B&H: stateless

Produces:
  data/processed/extended_eval_results.json   -- metrics table
  reports/figures/equity_curves_extended.png  -- equity curves with orig-test marker

Usage:
  python src/extended_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU; GTX 960 CC 5.2 incompatible

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from baselines import (
    BuyAndHoldPolicy,
    HMMPolicy,
    RolloutResult,
    _aggregate_features,
    fit_hmm,
    rollout,
)
from env import EnvironmentData, PortfolioEnv, PortfolioEnvConfig, load_environment_data

PROJECT_ROOT = Path(__file__).parent.parent
FEATURES_PATH = PROJECT_ROOT / "data/processed/market_features.parquet"
LATENT_PATH = PROJECT_ROOT / "data/processed/latent_states.parquet"
CUTOFFS_PATH = PROJECT_ROOT / "data/processed/split_cutoffs.json"
RL_CHECKPOINT = PROJECT_ROOT / "data/processed/lambda_0.05/ppo_frozen_latent_policy.zip"

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Annualized Sharpe (zero risk-free rate, unbiased std)."""
    r = np.asarray(daily_returns, dtype=np.float64)
    if len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("Sharpe requires at least two finite daily returns.")
    std = float(r.std(ddof=1))
    return 0.0 if std < 1e-12 else float(np.sqrt(TRADING_DAYS_PER_YEAR) * r.mean() / std)


def annualized_sortino(daily_returns: np.ndarray) -> float:
    """Annualized Sortino ratio (zero MAR, downside semi-deviation)."""
    r = np.asarray(daily_returns, dtype=np.float64)
    if len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("Sortino requires at least two finite daily returns.")
    downside = np.where(r < 0.0, r, 0.0)
    downside_std = float(np.sqrt(np.mean(downside ** 2)))
    if downside_std < 1e-12:
        return float("inf")
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * r.mean() / downside_std)


def max_drawdown(daily_returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (positive fraction)."""
    r = np.asarray(daily_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("max_drawdown requires all-finite daily returns.")
    equity = np.cumprod(1.0 + r)
    running_peak = np.maximum.accumulate(equity)
    return float(np.max((running_peak - equity) / running_peak))


def compute_metrics(result: RolloutResult, label: str) -> dict[str, Any]:
    """Compute the five required metrics for one rollout."""
    r = result.net_returns
    sortino = annualized_sortino(r)
    return {
        "strategy": label,
        "date_start": result.dates[0],
        "date_end": result.dates[-1],
        "n_steps": len(r),
        "cumulative_return": round(float(np.prod(1.0 + r) - 1.0), 6),
        "annualized_sharpe": round(annualized_sharpe(r), 6),
        "annualized_sortino": round(sortino, 6) if np.isfinite(sortino) else None,
        "max_drawdown": round(max_drawdown(r), 6),
        "mean_daily_turnover": round(float(np.mean(result.turnovers)), 6),
    }


# ---------------------------------------------------------------------------
# Environment factory for an arbitrary date window
# ---------------------------------------------------------------------------

def make_window_env(
    data: EnvironmentData,
    window_start_date: pd.Timestamp,
    window_end_date: pd.Timestamp,
) -> tuple[PortfolioEnv, int]:
    """Build a rollout environment for an arbitrary [start, end] date range.

    The start index is set to ``window_start_pos - 1`` so the first observation
    is the day immediately before the window (providing context), and the first
    action earns the first in-window return.  This mirrors the convention used
    by ``make_test_environment`` in baselines.py.

    Parameters
    ----------
    data:
        Validated environment data.
    window_start_date, window_end_date:
        Inclusive endpoints of the evaluation window.  Both must exist in
        ``data.dates``.

    Returns
    -------
    env, start_index:
        The configured environment and the positional start index (one before
        the first in-window date) for ``env.reset(options=...)``.
    """
    index = data.dates
    if window_start_date not in index:
        raise ValueError(f"window_start_date {window_start_date.date()} not in data index.")
    if window_end_date not in index:
        raise ValueError(f"window_end_date {window_end_date.date()} not in data index.")

    start_pos = int(index.get_loc(window_start_date))
    end_pos = int(index.get_loc(window_end_date))

    if start_pos == 0:
        raise ValueError("window_start_date is at position 0 — no preceding observation available.")
    if start_pos > end_pos:
        raise ValueError("window_start_date must be before window_end_date.")

    episode_length = end_pos - start_pos + 1  # inclusive count

    env = PortfolioEnv(
        latent_states=data.latent_states,
        log_returns=data.log_returns,
        train_start=start_pos - 1,
        train_end=end_pos + 1,   # half-open upper bound
        config=PortfolioEnvConfig(episode_length=episode_length, transaction_cost_rate=5e-4),
        dates=data.dates,
    )
    return env, start_pos - 1


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------

def run_rl(
    data: EnvironmentData,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    checkpoint_path: Path,
) -> RolloutResult:
    """Roll out the frozen RL checkpoint over the specified window."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"RL checkpoint not found: {checkpoint_path}")
    model = PPO.load(str(checkpoint_path), device="cpu")
    env, start_index = make_window_env(data, window_start, window_end)

    observation, _ = env.reset(options={"start_index": start_index})
    dates: list[str | None] = []
    net_returns: list[float] = []
    turnovers: list[float] = []
    weights: list[np.ndarray] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        dates.append(info["date"])
        net_returns.append(float(info["net_return"]))
        turnovers.append(float(info["turnover"]))
        weights.append(np.asarray(info["target_weights"], dtype=np.float64))

    if not net_returns:
        raise RuntimeError("RL rollout produced no steps.")
    return RolloutResult(
        dates=dates,
        net_returns=np.asarray(net_returns, dtype=np.float64),
        turnovers=np.asarray(turnovers, dtype=np.float64),
        target_weights=np.vstack(weights),
    )


def run_bah(
    data: EnvironmentData,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> RolloutResult:
    """Roll out buy-and-hold over the specified window."""
    env, start_index = make_window_env(data, window_start, window_end)
    policy = BuyAndHoldPolicy(env)
    return rollout(env, start_index, policy)


def run_hmm(
    data: EnvironmentData,
    features: pd.DataFrame,
    hmm_result: Any,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> RolloutResult:
    """Roll out the frozen HMM regime policy over the specified window.

    The HMM is already fitted (train-data only).  We pass the frozen
    ``hmm_result`` directly, so no refitting occurs.

    The ``HMMPolicy`` needs the positional index of the window start in
    *features* to index into the pre-computed aggregate observations.
    """
    index = data.dates
    start_pos = int(index.get_loc(window_start))
    env, start_index = make_window_env(data, window_start, window_end)
    policy = HMMPolicy(hmm_result, features, data.tickers, start_pos)
    return rollout(env, start_index, policy)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_equity_curves_extended(
    results_orig: dict[str, RolloutResult],
    results_ext: dict[str, RolloutResult],
    orig_test_start: pd.Timestamp,
    output_path: Path,
) -> None:
    """Equity curves for the extended window with original test start marked.

    Parameters
    ----------
    results_orig:
        Strategy → RolloutResult for the original test window.  Used only
        to extract cumulative returns for the original-window sub-segment;
        the extended window results already contain this sub-period.
    results_ext:
        Strategy → RolloutResult for the full extended window.
    orig_test_start:
        The date where the original test window begins (drawn as a vertical
        dashed line on the chart).
    output_path:
        Where to save the figure.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output_path.parent.mkdir(parents=True, exist_ok=True)

    colours = {
        "RL λ=0.05 (seed 17)": "#1f77b4",
        "HMM Regime": "#2ca02c",
        "Buy-and-Hold": "#ff7f0e",
    }
    linestyles = {
        "RL λ=0.05 (seed 17)": "-",
        "HMM Regime": "-.",
        "Buy-and-Hold": "--",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for label, result in results_ext.items():
        equity = np.cumprod(1.0 + result.net_returns) - 1.0
        dates = pd.to_datetime([d for d in result.dates if d is not None])
        if len(dates) != len(equity):
            raise ValueError(f"Date/equity length mismatch for {label}.")
        ax.plot(
            dates, equity * 100,
            label=label,
            color=colours.get(label),
            linestyle=linestyles.get(label, "-"),
            linewidth=1.8,
        )

    # Vertical line at original test window start
    ax.axvline(
        x=orig_test_start,
        color="red",
        linestyle=":",
        linewidth=1.4,
        label=f"Original test start ({orig_test_start.date()})",
    )

    # Shade the region left of the vertical line (extended portion)
    ax.axvspan(
        results_ext[list(results_ext.keys())[0]].dates[0],
        orig_test_start.isoformat()[:10],
        alpha=0.07,
        color="grey",
        label="Validation period (not in orig. test)",
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_title(
        "Extended Evaluation Window: 2016-08-17 → 2018-02-07\n"
        "Grey = validation-period extension; dashed red = original test window start"
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate()
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Extended equity curve plot saved: {output_path}")


# ---------------------------------------------------------------------------
# Comparison table printing
# ---------------------------------------------------------------------------

def print_comparison_table(
    orig_metrics: list[dict[str, Any]],
    ext_metrics: list[dict[str, Any]],
) -> None:
    """Print a side-by-side comparison table of all metrics."""
    sep = "=" * 100
    print(sep)
    print("EXTENDED EVALUATION — SIDE-BY-SIDE COMPARISON")
    print(sep)
    header = f"{'Strategy':<30} {'Window':<12} {'CumRet':>8} {'Sharpe':>7} {'Sortino':>8} {'MaxDD':>7} {'Turnover':>9}"
    print(header)
    print("-" * 100)

    strategy_order = ["RL λ=0.05 (seed 17)", "HMM Regime", "Buy-and-Hold"]

    orig_by_strategy = {m["strategy"]: m for m in orig_metrics}
    ext_by_strategy = {m["strategy"]: m for m in ext_metrics}

    for strategy in strategy_order:
        for label, metrics_map in [("original", orig_by_strategy), ("extended", ext_by_strategy)]:
            if strategy not in metrics_map:
                continue
            m = metrics_map[strategy]
            sortino_str = f"{m['annualized_sortino']:.4f}" if m["annualized_sortino"] is not None else "  inf"
            print(
                f"{strategy:<30} {label:<12} "
                f"{m['cumulative_return']:>+8.4%} {m['annualized_sharpe']:>7.4f} "
                f"{sortino_str:>8} {m['max_drawdown']:>7.4%} {m['mean_daily_turnover']:>9.4%}"
            )
        print()

    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data...")
    data = load_environment_data(FEATURES_PATH, LATENT_PATH, CUTOFFS_PATH)
    features = pd.read_parquet(FEATURES_PATH)
    cutoffs = json.loads(CUTOFFS_PATH.read_text(encoding="utf-8"))

    # Window definitions
    orig_test_start = pd.Timestamp(cutoffs["test"]["start"])   # 2017-05-15
    orig_test_end = pd.Timestamp(cutoffs["test"]["end"])        # 2018-02-07
    ext_start = pd.Timestamp(cutoffs["validation"]["start"])    # 2016-08-17
    ext_end = pd.Timestamp(cutoffs["test"]["end"])              # 2018-02-07

    print(f"\nWindow definitions:")
    print(f"  Original test: {orig_test_start.date()} to {orig_test_end.date()} "
          f"({int(data.dates.get_loc(orig_test_end)) - int(data.dates.get_loc(orig_test_start)) + 1} days)")
    print(f"  Extended:      {ext_start.date()} to {ext_end.date()} "
          f"({int(data.dates.get_loc(ext_end)) - int(data.dates.get_loc(ext_start)) + 1} days)")

    # Fit the HMM once using train data only (frozen, identical to original evaluation)
    print("\nFitting HMM on train split only (frozen — no refitting)...")
    hmm_result = fit_hmm(
        features, data.tickers, data.train_end, n_states=2, random_state=42
    )
    print(f"  HMM states: {hmm_result.n_states}")
    for i in range(hmm_result.n_states):
        rank_key = f"state_{i}_vol_rank_{i}"
        info = hmm_result.state_summary()["equity_fractions_by_vol_rank"][rank_key]
        print(f"  State {i} (vol_rank={i}): mean_vol={info['mean_realized_vol']:.5f}, "
              f"equity_frac={info['equity_fraction']:.2f}, train_days={info['train_days_assigned']}")

    # ---- Run all six rollouts ----
    print("\nRunning rollouts...")

    print("  [1/6] RL — original test window")
    rl_orig = run_rl(data, orig_test_start, orig_test_end, RL_CHECKPOINT)
    print(f"        steps={len(rl_orig.net_returns)}, dates={rl_orig.dates[0]}..{rl_orig.dates[-1]}")

    print("  [2/6] HMM — original test window")
    hmm_orig = run_hmm(data, features, hmm_result, orig_test_start, orig_test_end)
    print(f"        steps={len(hmm_orig.net_returns)}, dates={hmm_orig.dates[0]}..{hmm_orig.dates[-1]}")

    print("  [3/6] Buy-and-Hold — original test window")
    bah_orig = run_bah(data, orig_test_start, orig_test_end)
    print(f"        steps={len(bah_orig.net_returns)}, dates={bah_orig.dates[0]}..{bah_orig.dates[-1]}")

    print("  [4/6] RL — extended window")
    rl_ext = run_rl(data, ext_start, ext_end, RL_CHECKPOINT)
    print(f"        steps={len(rl_ext.net_returns)}, dates={rl_ext.dates[0]}..{rl_ext.dates[-1]}")

    print("  [5/6] HMM — extended window")
    hmm_ext = run_hmm(data, features, hmm_result, ext_start, ext_end)
    print(f"        steps={len(hmm_ext.net_returns)}, dates={hmm_ext.dates[0]}..{hmm_ext.dates[-1]}")

    print("  [6/6] Buy-and-Hold — extended window")
    bah_ext = run_bah(data, ext_start, ext_end)
    print(f"        steps={len(bah_ext.net_returns)}, dates={bah_ext.dates[0]}..{bah_ext.dates[-1]}")

    # ---- Compute metrics ----
    strategy_label_map = {
        "rl": "RL λ=0.05 (seed 17)",
        "hmm": "HMM Regime",
        "bah": "Buy-and-Hold",
    }

    orig_metrics = [
        compute_metrics(rl_orig, strategy_label_map["rl"]),
        compute_metrics(hmm_orig, strategy_label_map["hmm"]),
        compute_metrics(bah_orig, strategy_label_map["bah"]),
    ]
    ext_metrics = [
        compute_metrics(rl_ext, strategy_label_map["rl"]),
        compute_metrics(hmm_ext, strategy_label_map["hmm"]),
        compute_metrics(bah_ext, strategy_label_map["bah"]),
    ]

    # ---- Print table ----
    print()
    print_comparison_table(orig_metrics, ext_metrics)

    # ---- Validate date consistency ----
    for metrics_list, label in [(orig_metrics, "original"), (ext_metrics, "extended")]:
        starts = {m["date_start"] for m in metrics_list}
        ends = {m["date_end"] for m in metrics_list}
        if len(starts) != 1 or len(ends) != 1:
            raise RuntimeError(
                f"Date range inconsistency in {label} metrics: starts={starts}, ends={ends}"
            )

    # ---- Save JSON ----
    output_dir = PROJECT_ROOT / "data/processed"
    results = {
        "windows": {
            "original_test": {
                "start": str(orig_test_start.date()),
                "end": str(orig_test_end.date()),
                "n_steps": len(rl_orig.net_returns),
            },
            "extended": {
                "start": str(ext_start.date()),
                "end": str(ext_end.date()),
                "n_steps": len(rl_ext.net_returns),
                "description": "validation + test periods (2016-08-17 to 2018-02-07)",
            },
        },
        "original_test_metrics": orig_metrics,
        "extended_metrics": ext_metrics,
        "note": (
            "HMM was fit on train data only (train_end=867). "
            "RL uses the frozen lambda=0.05 seed-17 checkpoint. "
            "No retraining or refitting occurred. "
            "Extended window includes the validation period (not in training) "
            "plus the original test period."
        ),
    }
    json_path = output_dir / "extended_eval_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved: {json_path}")

    # ---- Plot ----
    results_ext_map = {
        strategy_label_map["rl"]: rl_ext,
        strategy_label_map["hmm"]: hmm_ext,
        strategy_label_map["bah"]: bah_ext,
    }
    results_orig_map = {
        strategy_label_map["rl"]: rl_orig,
        strategy_label_map["hmm"]: hmm_orig,
        strategy_label_map["bah"]: bah_orig,
    }
    fig_path = PROJECT_ROOT / "reports/figures/equity_curves_extended.png"
    plot_equity_curves_extended(
        results_orig_map, results_ext_map, orig_test_start, fig_path
    )

    # ---- Summary analysis ----
    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)

    for strat in ["rl", "hmm", "bah"]:
        label = strategy_label_map[strat]
        o = next(m for m in orig_metrics if m["strategy"] == label)
        e = next(m for m in ext_metrics if m["strategy"] == label)
        sharpe_change = e["annualized_sharpe"] - o["annualized_sharpe"]
        dd_change = e["max_drawdown"] - o["max_drawdown"]
        direction = "improves" if sharpe_change > 0 else "degrades"
        print(
            f"  {label}:\n"
            f"    Sharpe: orig={o['annualized_sharpe']:.4f} → ext={e['annualized_sharpe']:.4f} "
            f"(Δ={sharpe_change:+.4f}, {direction})\n"
            f"    MaxDD:  orig={o['max_drawdown']:.4%} → ext={e['max_drawdown']:.4%} "
            f"(Δ={dd_change:+.4%})\n"
        )

    orig_rl = next(m for m in orig_metrics if m["strategy"] == strategy_label_map["rl"])
    orig_hmm = next(m for m in orig_metrics if m["strategy"] == strategy_label_map["hmm"])
    ext_rl = next(m for m in ext_metrics if m["strategy"] == strategy_label_map["rl"])
    ext_hmm = next(m for m in ext_metrics if m["strategy"] == strategy_label_map["hmm"])

    print(f"  RL vs HMM Sharpe ranking:")
    print(f"    Original test:  RL={orig_rl['annualized_sharpe']:.4f}, HMM={orig_hmm['annualized_sharpe']:.4f} "
          f"→ {'RL leads' if orig_rl['annualized_sharpe'] > orig_hmm['annualized_sharpe'] else 'HMM leads'}")
    print(f"    Extended window: RL={ext_rl['annualized_sharpe']:.4f}, HMM={ext_hmm['annualized_sharpe']:.4f} "
          f"→ {'RL leads' if ext_rl['annualized_sharpe'] > ext_hmm['annualized_sharpe'] else 'HMM leads'}")

    print("=" * 70)


if __name__ == "__main__":
    main()
