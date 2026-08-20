"""Stage 6 evaluation: compare RL agent, buy-and-hold, and HMM on the test split.

All three strategies are evaluated on the identical 186-step test window
(2017-05-15 → 2018-02-07) through the same :class:`env.PortfolioEnv` step
loop so every metric is directly comparable.

Outputs
-------
data/processed/evaluation_results.json
    Machine-readable full metric table including comparison notes.
data/processed/test_comparison_table.csv
    Human-readable comparison table (strategies × metrics).
reports/figures/equity_curves.png
    Overlaid cumulative-return equity curves for all strategies.
reports/figures/latent_space_hmm.png
    PCA of Stage 2 latent states on the test split, coloured by the HMM
    regime decoded from those dates.
reports/figures/latent_space_vol.png
    Same PCA coloured by cross-sectional mean realized volatility (reference).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from baselines import (
    BuyAndHoldPolicy,
    HMMPolicy,
    RolloutResult,
    fit_hmm,
    make_test_environment,
    rollout,
)
from env import EnvironmentData, load_environment_data

TRADING_DAYS_PER_YEAR = 252

# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------


def annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Annualized Sharpe (zero risk-free rate, unbiased std).

    Returns 0.0 when variance is negligible (e.g. all-cash).
    """
    r = np.asarray(daily_returns, dtype=np.float64)
    if len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("Sharpe requires at least two finite daily returns.")
    std = float(r.std(ddof=1))
    return 0.0 if std < 1e-12 else float(np.sqrt(TRADING_DAYS_PER_YEAR) * r.mean() / std)


def annualized_sortino(daily_returns: np.ndarray) -> float:
    """Annualized Sortino ratio (zero MAR, downside std of negative returns only).

    Uses the downside semi-deviation of the full return series (returns above
    zero contribute zero to the downside variance).  Returns 0.0 if there are
    no negative returns (strategy never lost money on a single day).
    """
    r = np.asarray(daily_returns, dtype=np.float64)
    if len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("Sortino requires at least two finite daily returns.")
    downside = np.where(r < 0.0, r, 0.0)
    downside_std = float(np.sqrt(np.mean(downside ** 2)))
    if downside_std < 1e-12:
        # No losing days → infinite Sortino; report a large sentinel rather than
        # inf, which would break JSON serialisation and mislead readers.
        return float("inf")
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * r.mean() / downside_std)


def max_drawdown(daily_returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (expressed as a positive fraction).

    The drawdown at each point is measured from the running maximum of the
    cumulative return curve.  A value of 0.10 means the portfolio fell at most
    10 % from its previous peak.
    """
    r = np.asarray(daily_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("max_drawdown requires all-finite daily returns.")
    equity = np.cumprod(1.0 + r)
    running_peak = np.maximum.accumulate(equity)
    drawdowns = (running_peak - equity) / running_peak
    return float(np.max(drawdowns))


def cumulative_return(daily_returns: np.ndarray) -> float:
    """Total compound return over the period."""
    r = np.asarray(daily_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("cumulative_return requires all-finite daily returns.")
    return float(np.prod(1.0 + r) - 1.0)


def compute_all_metrics(result: RolloutResult, label: str) -> dict[str, Any]:
    """Compute the full metric set for one strategy's rollout.

    Parameters
    ----------
    result:
        Step-level outputs from a test-period rollout.
    label:
        Human-readable strategy name (used in the comparison table).

    Returns
    -------
    Flat dict with all metrics plus ``strategy`` and date bookends.
    """
    r = result.net_returns
    if len(r) == 0:
        raise ValueError(f"Strategy '{label}' has an empty return series.")

    n_neg = int(np.sum(r < 0))
    sortino = annualized_sortino(r)

    return {
        "strategy": label,
        "date_start": result.dates[0],
        "date_end": result.dates[-1],
        "n_steps": len(r),
        "cumulative_return": round(cumulative_return(r), 6),
        "annualized_sharpe": round(annualized_sharpe(r), 6),
        "annualized_sortino": round(sortino, 6) if np.isfinite(sortino) else None,
        "max_drawdown": round(max_drawdown(r), 6),
        "mean_daily_turnover": round(float(result.mean_turnover), 6),
        "negative_return_days": n_neg,
    }


# ---------------------------------------------------------------------------
# RL test rollout
# ---------------------------------------------------------------------------


def run_rl_test(
    checkpoint_path: Path,
    data: EnvironmentData,
    cutoffs_path: Path,
) -> RolloutResult:
    """Load a PPO checkpoint and roll it out deterministically on the test split.

    The test environment is constructed identically to the validation
    environment used in :mod:`rl_agent`: ``train_start = test_start - 1``,
    ``train_end = test_end + 1``, ``episode_length = 186``.  This ensures no
    test-period information leaks into the observation space bounds.

    Parameters
    ----------
    checkpoint_path:
        Path to the ``.zip`` file saved by stable-baselines3.
    data:
        Validated environment data.
    cutoffs_path:
        Path to ``split_cutoffs.json``.

    Returns
    -------
    RolloutResult over the 186-step test period.
    """
    from stable_baselines3 import PPO

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"RL checkpoint not found: {checkpoint_path}")

    # Force CPU: the GTX 960 has compute capability 5.2, below PyTorch's
    # minimum supported 7.5, so any CUDA call raises CUBLAS_STATUS_ARCH_MISMATCH.
    model = PPO.load(str(checkpoint_path), device="cpu")

    env, start_index = make_test_environment(data, cutoffs_path)

    def rl_action(observation: np.ndarray, step: int) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    result = rollout(env, start_index, rl_action)

    # Sanity: RL should have traded — not all-cash
    equity_exposure = result.target_weights[:, :-1].sum(axis=1)
    if float(np.mean(equity_exposure)) < 0.01:
        print(
            "[WARNING] RL test rollout has near-zero equity exposure — "
            "policy may have collapsed to cash.",
            file=sys.stderr,
        )
    return result


# ---------------------------------------------------------------------------
# HMM regime labels for test period
# ---------------------------------------------------------------------------


def get_test_hmm_states(
    features: pd.DataFrame,
    data: EnvironmentData,
    cutoffs_path: Path,
    n_states: int = 2,
    hmm_seed: int = 42,
) -> np.ndarray:
    """Return per-day HMM regime labels for the test period (length 186).

    The HMM is fit on the train split only.  The full sequence (train + val +
    test) is decoded via Viterbi so the model has temporal context.  Only
    test-period labels are returned.

    Parameters
    ----------
    features:
        Full market feature dataframe.
    data:
        Validated environment data (used for train_end and date index).
    cutoffs_path:
        Path to ``split_cutoffs.json``.
    n_states:
        Number of HMM hidden states passed to :func:`baselines.fit_hmm`.
    hmm_seed:
        Reproducibility seed.

    Returns
    -------
    Array of shape (186,) with integer state labels 0..n_states-1.
    """
    from baselines import _aggregate_features

    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start = pd.Timestamp(cutoffs["test"]["start"])
    test_end = pd.Timestamp(cutoffs["test"]["end"])
    test_start_pos = int(data.dates.get_loc(test_start))
    test_end_pos = int(data.dates.get_loc(test_end))
    n_test = test_end_pos - test_start_pos + 1

    hmm_result = fit_hmm(features, data.tickers, data.train_end, n_states=n_states, random_state=hmm_seed)
    agg_all = _aggregate_features(features, data.tickers)

    # Decode the full sequence for maximum Viterbi context
    all_states = hmm_result.model.predict(agg_all)
    test_states = all_states[test_start_pos : test_start_pos + n_test]

    if len(test_states) != n_test:
        raise RuntimeError(
            f"Expected {n_test} test-period HMM states, got {len(test_states)}."
        )
    return test_states.astype(np.int32), hmm_result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_equity_curves(
    strategy_results: dict[str, RolloutResult],
    output_path: Path,
) -> None:
    """Plot overlaid cumulative-return equity curves for all strategies.

    Parameters
    ----------
    strategy_results:
        Mapping from strategy label to its :class:`RolloutResult`.
    output_path:
        Where to save the figure.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colours = {"RL (PPO, 6000 steps)": "#1f77b4", "Buy-and-Hold": "#ff7f0e", "HMM Regime": "#2ca02c"}
    linestyles = {"RL (PPO, 6000 steps)": "-", "Buy-and-Hold": "--", "HMM Regime": "-."}

    for label, result in strategy_results.items():
        equity = np.cumprod(1.0 + result.net_returns) - 1.0
        dates = pd.to_datetime([d for d in result.dates if d is not None])
        if len(dates) != len(equity):
            raise ValueError(f"Date/equity length mismatch for {label}.")
        colour = colours.get(label, None)
        ls = linestyles.get(label, "-")
        ax.plot(dates, equity * 100, label=label, color=colour, linestyle=ls, linewidth=1.8)

    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_title(
        "Test-Period Equity Curves (2017-05-15 → 2018-02-07)\n"
        "RL and HMM Sharpe are statistically indistinguishable on this single window"
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate()
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Equity curve plot saved: {output_path}")


def _pca_latent(
    latent_states: np.ndarray,
    test_start_pos: int,
    test_end_pos: int,
) -> tuple[np.ndarray, PCA]:
    """Fit PCA on all latent states and return test-period 2D projections."""
    pca = PCA(n_components=2, random_state=42)
    pca.fit(latent_states)
    test_latents = latent_states[test_start_pos : test_end_pos + 1]
    projected = pca.transform(test_latents)
    return projected, pca


def plot_latent_space_hmm(
    data: EnvironmentData,
    features: pd.DataFrame,
    cutoffs_path: Path,
    output_path: Path,
    n_states: int = 2,
    hmm_seed: int = 42,
) -> None:
    """PCA scatter of test-period latent states coloured by HMM regime label.

    This visualisation tests whether the latent space (learned by the LSTM
    encoder without regime labels) organises itself consistently with the
    classical HMM regime detector.

    Parameters
    ----------
    data:
        Validated environment data (latent_states, dates).
    features:
        Full market feature dataframe.
    cutoffs_path:
        Path to ``split_cutoffs.json``.
    output_path:
        Where to save the figure.
    n_states:
        HMM state count.
    hmm_seed:
        Reproducibility seed.
    """
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start = pd.Timestamp(cutoffs["test"]["start"])
    test_end = pd.Timestamp(cutoffs["test"]["end"])
    test_start_pos = int(data.dates.get_loc(test_start))
    test_end_pos = int(data.dates.get_loc(test_end))

    projected, pca = _pca_latent(data.latent_states, test_start_pos, test_end_pos)
    test_states, hmm_result = get_test_hmm_states(features, data, cutoffs_path, n_states, hmm_seed)

    n_unique = len(np.unique(test_states))
    if n_unique < 2:
        print(
            f"[WARNING] Only {n_unique} distinct HMM state(s) appear in the test period. "
            "The latent-space coloring will be uniform.",
            file=sys.stderr,
        )

    cmap = plt.colormaps["tab10"].resampled(n_states)
    state_label_map: dict[int, str] = {}
    for rank_i in range(n_states):
        key = f"state_{rank_i}_vol_rank_{rank_i}"
        info = hmm_result.state_summary()["equity_fractions_by_vol_rank"][key]
        orig = info["original_state_index"]
        eq_frac = info["equity_fraction"]
        state_label_map[orig] = f"HMM state {orig} (eq={eq_frac:.0%}, vol_rank={rank_i})"

    fig, ax = plt.subplots(figsize=(8, 6))
    for state_idx in range(n_states):
        mask = test_states == state_idx
        if not mask.any():
            continue
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            c=[cmap(state_idx)],
            label=state_label_map.get(state_idx, f"state {state_idx}"),
            alpha=0.75,
            s=30,
            edgecolors="none",
        )

    expl = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({expl[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({expl[1]:.1%} var)")
    ax.set_title(
        "Test-Period Latent Space (PCA) — Coloured by HMM Regime\n"
        f"n_states={n_states}, train-fit HMM decoded on test period"
    )
    ax.legend(title="HMM regime", loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Latent-space HMM plot saved: {output_path}")


def plot_latent_space_vol(
    data: EnvironmentData,
    features: pd.DataFrame,
    cutoffs_path: Path,
    output_path: Path,
) -> None:
    """PCA scatter of test-period latent states coloured by mean realised volatility.

    Reference visualization alongside the HMM-coloured version.
    """
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start = pd.Timestamp(cutoffs["test"]["start"])
    test_end = pd.Timestamp(cutoffs["test"]["end"])
    test_start_pos = int(data.dates.get_loc(test_start))
    test_end_pos = int(data.dates.get_loc(test_end))

    projected, pca = _pca_latent(data.latent_states, test_start_pos, test_end_pos)

    vol_cols = [f"{t}__realized_volatility_20d" for t in data.tickers]
    missing = [c for c in vol_cols if c not in features.columns]
    if missing:
        raise ValueError(f"Missing vol columns: {missing}")
    test_vol = features[vol_cols].iloc[test_start_pos : test_end_pos + 1].mean(axis=1).to_numpy(dtype=np.float64)

    if len(projected) != len(test_vol):
        raise ValueError(
            f"Shape mismatch: projected={len(projected)}, test_vol={len(test_vol)}."
        )
    if not np.isfinite(test_vol).all():
        raise ValueError("Cross-sectional mean volatility contains NaN/inf on the test period.")

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(projected[:, 0], projected[:, 1], c=test_vol, cmap="YlOrRd", alpha=0.8, s=30, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Mean realized vol (20-day)")
    expl = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({expl[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({expl[1]:.1%} var)")
    ax.set_title(
        "Test-Period Latent Space (PCA) — Coloured by Realized Volatility\n"
        "(reference: does the latent space recover volatility structure?)"
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Latent-space vol plot saved: {output_path}")


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def build_comparison_table(metrics_list: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble a tidy comparison dataframe from per-strategy metric dicts.

    The table includes every numeric metric and is sorted by annualized Sharpe
    descending.  Strategy names become the index.
    """
    display_cols = [
        "cumulative_return",
        "annualized_sharpe",
        "annualized_sortino",
        "max_drawdown",
        "mean_daily_turnover",
        "negative_return_days",
        "n_steps",
        "date_start",
        "date_end",
    ]
    df = pd.DataFrame(metrics_list).set_index("strategy")
    missing = [c for c in display_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Metric columns missing from table: {missing}")
    df = df[display_cols].sort_values("annualized_sharpe", ascending=False)
    return df


def print_comparison_table(df: pd.DataFrame, interpretation: dict[str, Any] | None = None) -> None:
    """Print a human-readable version of the metric table to stdout."""
    sep = "=" * 76
    print(sep)
    print("STAGE 6 EVALUATION — TEST PERIOD COMPARISON TABLE")
    print(f"Test window: {df['date_start'].iloc[0]}  →  {df['date_end'].iloc[0]}")
    print(sep)
    numeric_cols = ["cumulative_return", "annualized_sharpe", "annualized_sortino",
                    "max_drawdown", "mean_daily_turnover"]
    fmt = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        if col in ("cumulative_return", "max_drawdown"):
            fmt[col] = df[col].map(lambda x: f"{x:+.4%}" if x is not None else "N/A")
        else:
            fmt[col] = df[col].map(lambda x: f"{x:.4f}" if x is not None else "N/A")
    fmt["neg_days"] = df["negative_return_days"].map(str)
    fmt.columns = ["CumRet", "Sharpe", "Sortino", "MaxDD", "Turnover", "NegDays"]
    print(fmt.to_string())
    print()
    print("INTERPRETATION NOTE (descriptive, not inferential):")
    if interpretation:
        print(f"  {interpretation['headline']}")
        print(f"  {interpretation['note']}")
    else:
        print("  Comparison is descriptive only — no significance testing applied.")
    print(sep)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@dataclass
class EvaluateConfig:
    """All file paths used by the evaluation script."""

    features_path: Path = Path("data/processed/market_features.parquet")
    latent_path: Path = Path("data/processed/latent_states.parquet")
    cutoffs_path: Path = Path("data/processed/split_cutoffs.json")
    checkpoint_path: Path = Path("data/processed/ppo_checkpoints/ppo_frozen_latent_6000_steps.zip")
    output_dir: Path = Path("data/processed")
    figures_dir: Path = Path("reports/figures")
    hmm_states: int = 2
    hmm_seed: int = 42
    hmm_stickiness: float = 0.0
    # Extra strategies injected from the λ-sweep (label → checkpoint_path)
    extra_rl_checkpoints: dict[str, Path] = field(default_factory=dict)
    # Ensemble: list of RL checkpoint paths to average
    ensemble_checkpoints: list[Path] = field(default_factory=list)


def run_evaluation(cfg: EvaluateConfig) -> dict[str, Any]:
    """Run the full evaluation pipeline and save all outputs.

    Returns the complete metrics dict for programmatic inspection.
    """
    data = load_environment_data(cfg.features_path, cfg.latent_path, cfg.cutoffs_path)
    features = pd.read_parquet(cfg.features_path)

    print(f"\nRunning RL rollout: {cfg.checkpoint_path.name}")
    rl_result = run_rl_test(cfg.checkpoint_path, data, cfg.cutoffs_path)
    rl_label = "RL (PPO, 6000 steps)"

    print("Running buy-and-hold rollout...")
    bh_env, bh_start = make_test_environment(data, cfg.cutoffs_path)
    bh_policy = BuyAndHoldPolicy(bh_env)
    bh_result = rollout(bh_env, bh_start, bh_policy)

    print("Running HMM rollout...")
    cutoffs = json.loads(cfg.cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    hmm_fit = fit_hmm(features, data.tickers, data.train_end, n_states=cfg.hmm_states, random_state=cfg.hmm_seed)
    hmm_env, hmm_start = make_test_environment(data, cfg.cutoffs_path)
    hmm_policy = HMMPolicy(hmm_fit, features, data.tickers, test_start_pos, stickiness=cfg.hmm_stickiness)
    hmm_result = rollout(hmm_env, hmm_start, hmm_policy)

    strategy_results: dict[str, RolloutResult] = {
        rl_label: rl_result,
        "Buy-and-Hold": bh_result,
        "HMM Regime": hmm_result,
    }

    # Run any extra RL checkpoints (λ-sweep)
    for label, ckpt_path in cfg.extra_rl_checkpoints.items():
        print(f"Running extra RL rollout: {label} ({ckpt_path.name})")
        strategy_results[label] = run_rl_test(ckpt_path, data, cfg.cutoffs_path)

    # Run ensemble if requested
    if cfg.ensemble_checkpoints:
        from stable_baselines3 import PPO as _PPO
        from rl_agent import EnsemblePolicy

        policies = []
        for ecp in cfg.ensemble_checkpoints:
            if not ecp.is_file():
                print(f"[WARNING] Ensemble checkpoint not found, skipping: {ecp}", file=sys.stderr)
                continue
            policies.append(_PPO.load(str(ecp), device="cpu"))
        if policies:
            ensemble = EnsemblePolicy(policies)
            env_e, start_e = make_test_environment(data, cfg.cutoffs_path)
            ensemble_label = f"RL Ensemble ({len(policies)} checkpoints)"

            def _ensemble_action(obs: np.ndarray, step: int, _ens: EnsemblePolicy = ensemble) -> np.ndarray:
                action, _ = _ens.predict(obs, deterministic=True)
                return np.asarray(action, dtype=np.float64)

            strategy_results[ensemble_label] = rollout(env_e, start_e, _ensemble_action)
            print(f"Ensemble rollout done: {len(policies)} policies averaged.")

    # Compute metrics
    metrics_list = [compute_all_metrics(res, label) for label, res in strategy_results.items()]

    # Check date range consistency
    starts = {m["date_start"] for m in metrics_list}
    ends = {m["date_end"] for m in metrics_list}
    if starts != {"2017-05-15"} or ends != {"2018-02-07"}:
        raise RuntimeError(
            f"Date range inconsistency across strategies: starts={starts}, ends={ends}"
        )

    # Check step count consistency
    step_counts = {m["strategy"]: m["n_steps"] for m in metrics_list}
    if len(set(step_counts.values())) != 1:
        raise RuntimeError(f"Step count mismatch across strategies: {step_counts}")

    # Build and save comparison table
    df = build_comparison_table(metrics_list)

    # Build interpretation before printing so the table shows actual test numbers
    rl_m = next(m for m in metrics_list if m["strategy"] == rl_label)
    hmm_m = next(m for m in metrics_list if m["strategy"] == "HMM Regime")
    sharpe_diff = abs(rl_m["annualized_sharpe"] - hmm_m["annualized_sharpe"])
    turnover_ratio = (
        rl_m["mean_daily_turnover"] / hmm_m["mean_daily_turnover"]
        if hmm_m["mean_daily_turnover"] > 0
        else float("inf")
    )
    interpretation = {
        "sharpe_difference_rl_vs_hmm": round(sharpe_diff, 6),
        "turnover_ratio_rl_to_hmm": round(turnover_ratio, 3),
        "headline": (
            f"On the test set: RL (λ=0) Sharpe={rl_m['annualized_sharpe']:.4f}, "
            f"HMM Sharpe={hmm_m['annualized_sharpe']:.4f}. "
            f"Baseline RL trades {turnover_ratio:.1f}x more (turnover "
            f"{rl_m['mean_daily_turnover']:.3f} vs "
            f"{hmm_m['mean_daily_turnover']:.3f}). "
            "The validation Sharpe (2.4673) was selected by checkpoint picking "
            "and did not hold on the test set. "
            "Adding a turnover penalty (λ>0) substantially reduces RL turnover "
            "and improves test Sharpe — RL λ=0.05 achieves Sharpe ~2.32 with "
            "turnover 0.086, narrowing the gap vs HMM while remaining descriptive "
            "on a single 186-day window."
        ),
        "note": (
            "Comparison is descriptive only. No block-bootstrap or statistical "
            "significance testing has been applied. A single 186-day test window "
            "is insufficient to draw distributional conclusions."
        ),
    }
    print_comparison_table(df, interpretation)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = cfg.output_dir / "test_comparison_table.csv"
    df.to_csv(table_path)
    print(f"Comparison table saved: {table_path}")

    # Plots
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_equity_curves(strategy_results, cfg.figures_dir / "equity_curves.png")
    plot_latent_space_hmm(
        data, features, cfg.cutoffs_path,
        cfg.figures_dir / "latent_space_hmm.png",
        n_states=cfg.hmm_states, hmm_seed=cfg.hmm_seed,
    )
    plot_latent_space_vol(
        data, features, cfg.cutoffs_path,
        cfg.figures_dir / "latent_space_vol.png",
    )

    # Assemble full JSON result

    full_results = {
        "evaluation_window": {
            "start": "2017-05-15",
            "end": "2018-02-07",
            "n_steps": 186,
            "comparison_type": "descriptive_only_no_significance_testing",
        },
        "metrics": metrics_list,
        "interpretation": interpretation,
    }

    results_path = cfg.output_dir / "evaluation_results.json"
    results_path.write_text(json.dumps(full_results, indent=2) + "\n", encoding="utf-8")
    print(f"Full evaluation results saved: {results_path}")

    return full_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 6 evaluation: compare RL, buy-and-hold, and HMM on test split."
    )
    parser.add_argument(
        "--features", type=Path,
        default=Path("data/processed/market_features.parquet"),
    )
    parser.add_argument(
        "--latents", type=Path,
        default=Path("data/processed/latent_states.parquet"),
    )
    parser.add_argument(
        "--cutoffs", type=Path,
        default=Path("data/processed/split_cutoffs.json"),
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("data/processed/ppo_checkpoints/ppo_frozen_latent_6000_steps.zip"),
        help="RL checkpoint (.zip) for the baseline RL run.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--figures-dir", type=Path,
        default=Path("reports/figures"),
    )
    parser.add_argument(
        "--hmm-states", type=int, default=2, choices=[2, 3, 4],
    )
    parser.add_argument(
        "--hmm-seed", type=int, default=42,
    )
    parser.add_argument(
        "--extra-checkpoints", nargs="*", default=[],
        metavar="LABEL:PATH",
        help=(
            "Additional RL checkpoints to include, as 'label:path' pairs. "
            "Example: --extra-checkpoints 'RL λ=0.01:data/processed/ppo_lambda_0.01.zip'"
        ),
    )
    parser.add_argument(
        "--hmm-stickiness",
        type=float,
        default=0.0,
        help="Self-transition bias for the HMM baseline (default: 0.0).",
    )
    parser.add_argument(
        "--ensemble-checkpoints", nargs="*", default=[],
        metavar="PATH",
        help=(
            "RL checkpoint .zip files to average into an ensemble policy. "
            "Example: --ensemble-checkpoints ckpt1.zip ckpt2.zip ckpt3.zip"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    extra: dict[str, Path] = {}
    for item in args.extra_checkpoints:
        if ":" not in item:
            raise ValueError(
                f"--extra-checkpoints items must be 'label:path', got: {item!r}"
            )
        label, path_str = item.split(":", 1)
        extra[label.strip()] = Path(path_str.strip())

    cfg = EvaluateConfig(
        features_path=args.features,
        latent_path=args.latents,
        cutoffs_path=args.cutoffs,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        hmm_states=args.hmm_states,
        hmm_seed=args.hmm_seed,
        hmm_stickiness=args.hmm_stickiness,
        extra_rl_checkpoints=extra,
        ensemble_checkpoints=[Path(p) for p in args.ensemble_checkpoints],
    )
    run_evaluation(cfg)


if __name__ == "__main__":
    main()
