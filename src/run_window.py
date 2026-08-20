"""Run the full latent-RL pipeline on a named evaluation window.

Each window gets its own directory under data/processed/windows/<name>/ with
independent market_features, split_cutoffs, latent_states, encoder, baselines,
and multi-seed PPO results.  The existing window (2013-2018) in data/processed/
is never touched.

Usage:
    python src/run_window.py --window covid
    python src/run_window.py --window rate_hike
    python src/run_window.py --window covid --skip-encoder --skip-baselines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from baselines import (
    buy_and_hold_action_fn,
    fit_hmm,
    make_test_environment,
    rollout,
    run_buy_and_hold,
    run_hmm_regime,
    _EQUITY_FRACTIONS,
    BuyAndHoldPolicy,
    HMMPolicy,
)
from data_pipeline import (
    PipelineConfig,
    clean_and_align,
    engineer_features,
    chronological_splits,
    load_market_data,
    build_summary,
    feature_statistics,
)
from encoder import EncoderConfig, build_artifacts
from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import PPOConfig, train_policy, EnsemblePolicy

PROJECT_ROOT = Path(__file__).parent.parent
TICKERS = ("AAPL", "MSFT", "NVDA", "JPM", "GS", "KO", "PG", "XOM")
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]
LAMBDA = 0.05

WINDOWS = {
    "covid": {
        "description": "COVID-spanning window: pre-COVID calm, crash, and recovery",
        "yfinance_start": "2018-01-01",
        "yfinance_end": "2022-06-30",
        "csv_name": "yfinance_covid.csv",
    },
    "rate_hike": {
        "description": "Rate-hike window: tightening cycle and aftermath",
        "yfinance_start": "2021-10-01",
        "yfinance_end": "2025-06-30",
        "csv_name": "yfinance_rate_hike.csv",
    },
}


# ---------------------------------------------------------------------------
# Stage 0: Data acquisition
# ---------------------------------------------------------------------------


def pull_yfinance_data(window_name: str, force: bool = False) -> Path:
    """Pull OHLCV via yfinance and save in Kaggle-compatible CSV format.

    Uses ``Adj Close`` (dividend/split adjusted) as the ``close`` column so
    that downstream feature engineering matches the Kaggle CSV semantics.
    """
    cfg = WINDOWS[window_name]
    csv_path = PROJECT_ROOT / "data" / "raw" / cfg["csv_name"]

    if csv_path.exists() and not force:
        print(f"[DATA] Using cached: {csv_path}")
        return csv_path

    print(f"[DATA] Pulling {cfg['yfinance_start']} to {cfg['yfinance_end']} for {len(TICKERS)} tickers...")
    t0 = time.time()
    raw = yf.download(
        TICKERS,
        start=cfg["yfinance_start"],
        end=cfg["yfinance_end"],
        auto_adjust=False,
        progress=False,
    )
    t1 = time.time()
    print(f"[DATA] Downloaded in {t1-t0:.1f}s, shape={raw.shape}")

    if raw.empty:
        raise RuntimeError(f"yfinance returned empty data for {window_name}")

    # yfinance multi-ticker returns MultiIndex columns: (PriceType, Ticker)
    # Use Adj Close (dividend/split adjusted) to match Kaggle CSV semantics.
    rows = []
    for ticker in TICKERS:
        try:
            adj_close = raw[("Adj Close", ticker)]
            volume = raw[("Volume", ticker)]
        except KeyError:
            print(f"[DATA] WARNING: ticker {ticker} not found in yfinance output, skipping")
            continue
        combined = pd.DataFrame({"adjclose": adj_close, "volume": volume}).dropna(subset=["adjclose"])
        for dt, row in combined.iterrows():
            rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "close": float(row["adjclose"]),
                "volume": float(row["volume"]),
                "Name": ticker,
            })

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[DATA] Saved {len(df)} rows to {csv_path}")
    return csv_path


def sanity_check_adjusted_close() -> None:
    """Compare yfinance vs Kaggle adjusted-close prices at the 2018 seam.

    Checks that daily returns are consistent across sources.  Absolute price
    levels may differ due to different base-date normalization of the dividend/
    split adjustment — this is expected and harmless because each window uses
    its own self-consistent data.  What matters is that the *daily returns*
    (the basis for all features) agree.

    Raises RuntimeError if any ticker shows >0.5% mean absolute return difference
    or return correlation < 0.98.
    """
    kaggle_csv = PROJECT_ROOT / "data" / "raw" / "all_stocks_5yr.csv"
    if not kaggle_csv.exists():
        print("[SANITY] Kaggle CSV not found, skipping sanity check")
        return

    print("\n[SANITY] Checking adjusted-close alignment at 2018 seam...")
    print("[SANITY] Pulling Jan 2018 overlap from yfinance...")

    overlap_start = "2018-01-01"
    overlap_end = "2018-01-31"

    raw = yf.download(
        TICKERS,
        start=overlap_start,
        end=overlap_end,
        auto_adjust=False,
        progress=False,
    )

    if raw.empty:
        print("[SANITY] WARNING: yfinance returned empty data for overlap period, skipping")
        return

    # Load Kaggle CSV
    from data_pipeline import _canonicalise_csv
    kaggle_df = _canonicalise_csv(kaggle_csv)
    kaggle_df["date"] = pd.to_datetime(kaggle_df["date"])
    kaggle_df = kaggle_df[
        (kaggle_df["date"] >= overlap_start) & (kaggle_df["date"] <= overlap_end)
    ]

    max_ret_mae = 0.0
    min_ret_corr = 1.0
    for ticker in TICKERS:
        try:
            yf_adj = raw[("Adj Close", ticker)].dropna()
        except KeyError:
            print(f"  {ticker}: NOT FOUND in yfinance output")
            continue

        kaggle_t = kaggle_df[kaggle_df["ticker"] == ticker].set_index("date")["close"]
        if kaggle_t.empty:
            print(f"  {ticker}: NOT FOUND in Kaggle CSV for overlap period")
            continue

        # Align on common dates
        common_dates = yf_adj.index.intersection(kaggle_t.index)
        if len(common_dates) == 0:
            print(f"  {ticker}: NO overlapping dates")
            continue

        yf_vals = yf_adj.loc[common_dates]
        kag_vals = kaggle_t.loc[common_dates]

        # Price-level ratio (will differ due to different base dates — expected)
        ratio = yf_vals / kag_vals
        ratio_std = ratio.std()

        # Daily returns comparison (the actual check that matters)
        yf_ret = yf_vals.pct_change().dropna()
        kag_ret = kag_vals.pct_change().dropna()
        common_ret_dates = yf_ret.index.intersection(kag_ret.index)

        if len(common_ret_dates) > 0:
            ret_mae = (yf_ret.loc[common_ret_dates] - kag_ret.loc[common_ret_dates]).abs().mean()
            ret_corr = yf_ret.loc[common_ret_dates].corr(kag_ret.loc[common_ret_dates])
        else:
            ret_mae = float("nan")
            ret_corr = float("nan")

        max_ret_mae = max(max_ret_mae, ret_mae if ret_mae == ret_mae else 0)
        min_ret_corr = min(min_ret_corr, ret_corr if ret_corr == ret_corr else 1)

        status = "OK" if ret_mae < 0.005 and (ret_corr if ret_corr == ret_corr else 0) >= 0.98 else "MISMATCH"
        print(f"  {ticker}: {len(common_dates)} common dates, "
              f"price_ratio_std={ratio_std:.6f}, "
              f"return_MAE={ret_mae:.6f}, return_corr={ret_corr:.6f} [{status}]")

    if max_ret_mae >= 0.005 or min_ret_corr < 0.98:
        raise RuntimeError(
            f"Adjusted-close sanity check FAILED: max return MAE = {max_ret_mae:.6f}, "
            f"min return correlation = {min_ret_corr:.6f}. "
            f"The yfinance and Kaggle data sources are not aligned at the seam. "
            f"Do not proceed with training."
        )
    print(f"[SANITY] PASSED — max return MAE = {max_ret_mae:.6f}, "
          f"min return correlation = {min_ret_corr:.6f}")
    print("[SANITY] Note: absolute price levels may differ due to different "
          "base-date normalization, but daily returns (used for all features) "
          "are consistent.")


# ---------------------------------------------------------------------------
# Stage 1: Feature engineering
# ---------------------------------------------------------------------------


def run_data_pipeline(window_name: str, csv_path: Path) -> tuple[Path, Path]:
    """Run the data pipeline and return (features_path, cutoffs_path)."""
    window_dir = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    window_dir.mkdir(parents=True, exist_ok=True)
    features_path = window_dir / "market_features.parquet"
    cutoffs_path = window_dir / "split_cutoffs.json"
    summary_path = window_dir / "data_summary.json"

    print(f"\n[STAGE 1] Data pipeline for '{window_name}'...")
    t0 = time.time()
    config = PipelineConfig(TICKERS, missing_threshold=0.05, max_forward_fill_days=3)
    market_data = load_market_data(csv_path, TICKERS)
    aligned, metadata = clean_and_align(market_data, config)
    features = engineer_features(aligned, metadata["included_tickers"])
    if features.empty:
        raise ValueError("No rows remain after feature warm-up.")

    splits = chronological_splits(features.index)
    summary = build_summary(features, metadata, splits)

    features.to_parquet(features_path, engine="pyarrow")
    cutoffs_path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    t1 = time.time()
    print(f"[STAGE 1] Done in {t1-t0:.1f}s")
    print(f"  Features shape: {features.shape}")
    print(f"  Date range: {features.index.min().date()} to {features.index.max().date()}")
    print(f"  Train: {splits['train']['start']} to {splits['train']['end']} ({splits['train']['rows']} rows)")
    print(f"  Val:   {splits['validation']['start']} to {splits['validation']['end']} ({splits['validation']['rows']} rows)")
    print(f"  Test:  {splits['test']['start']} to {splits['test']['end']} ({splits['test']['rows']} rows)")

    return features_path, cutoffs_path


# ---------------------------------------------------------------------------
# Stage 2: Encoder
# ---------------------------------------------------------------------------


def run_encoder(window_name: str, features_path: Path, cutoffs_path: Path) -> Path:
    """Train the LSTM encoder and return the latent states path."""
    window_dir = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    latent_path = window_dir / "latent_states.parquet"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / f"window_{window_name}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[STAGE 2] Encoder for '{window_name}'...")
    t0 = time.time()
    cfg = EncoderConfig()
    result = build_artifacts(
        features_path=features_path,
        cutoffs_path=cutoffs_path,
        output_directory=window_dir,
        figures_directory=figures_dir,
        config=cfg,
        device_name="cpu",
    )
    t1 = time.time()
    print(f"[STAGE 2] Done in {t1-t0:.1f}s")
    print(f"  Best epoch: {result['best_epoch']}, train loss: {result['final_train_loss']:.6f}, val loss: {result['final_validation_loss']:.6f}")

    return latent_path


# ---------------------------------------------------------------------------
# Stage 3: Baselines
# ---------------------------------------------------------------------------


def run_baselines(window_name: str, features_path: Path, cutoffs_path: Path) -> dict:
    """Run buy-and-hold and HMM baselines, return results dict."""
    window_dir = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    output_path = window_dir / "baselines_results.json"

    print(f"\n[STAGE 3] Baselines for '{window_name}'...")
    t0 = time.time()
    data = load_environment_data(features_path, window_dir / "latent_states.parquet", cutoffs_path)
    features = pd.read_parquet(features_path)

    # Buy-and-hold
    bh_result = run_buy_and_hold(data, cutoffs_path)
    bh_metrics = compute_all_metrics(bh_result, "Buy & Hold")

    # HMM 2-state (original)
    hmm2_rollout, hmm2_model = run_hmm_regime(
        data=data, features=features, cutoffs_path=cutoffs_path,
        n_states=2, random_state=42,
    )
    hmm2_metrics = compute_all_metrics(hmm2_rollout, "HMM 2-state")

    # HMM 2-state lagged
    hmm2l_rollout, hmm2l_model = run_hmm_regime(
        data=data, features=features, cutoffs_path=cutoffs_path,
        n_states=2, random_state=42, lag_features=True,
    )
    hmm2l_metrics = compute_all_metrics(hmm2l_rollout, "HMM 2-state lagged")

    # HMM 2-state soft posterior
    hmm2s_rollout, hmm2s_model = run_hmm_regime(
        data=data, features=features, cutoffs_path=cutoffs_path,
        n_states=2, random_state=42,
    )
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    equity_fracs = np.asarray(_EQUITY_FRACTIONS[2], dtype=np.float64)
    state_eq = np.empty(2, dtype=np.float64)
    for ri, si in enumerate(hmm2s_model.vol_rank):
        state_eq[si] = equity_fracs[ri]
    soft_env, soft_start = make_test_environment(data, cutoffs_path)
    soft_policy = HMMPolicy(hmm2s_model, features, data.tickers, test_start_pos)
    hmm2s_result = rollout(soft_env, soft_start,
                           lambda obs, step: soft_policy.allocate_soft(obs, step, state_eq))
    hmm2s_metrics = compute_all_metrics(hmm2s_result, "HMM 2-state soft")

    # HMM 3-state
    hmm3_rollout, hmm3_model = run_hmm_regime(
        data=data, features=features, cutoffs_path=cutoffs_path,
        n_states=3, random_state=42,
    )
    hmm3_metrics = compute_all_metrics(hmm3_rollout, "HMM 3-state")

    t1 = time.time()
    print(f"[STAGE 3] Done in {t1-t0:.1f}s")

    results = {
        "window": window_name,
        "test_start": cutoffs["test"]["start"],
        "test_end": cutoffs["test"]["end"],
        "test_steps": cutoffs["test"]["rows"],
        "buy_and_hold": bh_metrics,
        "hmm_2state": hmm2_metrics,
        "hmm_2state_lagged": hmm2l_metrics,
        "hmm_2state_soft": hmm2s_metrics,
        "hmm_3state": hmm3_metrics,
    }
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"\n  Buy & Hold: Sharpe={bh_metrics['annualized_sharpe']:.4f}, CumRet={bh_metrics['cumulative_return']:+.4%}")
    print(f"  HMM 2-state: Sharpe={hmm2_metrics['annualized_sharpe']:.4f}, CumRet={hmm2_metrics['cumulative_return']:+.4%}")
    print(f"  HMM 2-state soft: Sharpe={hmm2s_metrics['annualized_sharpe']:.4f}, CumRet={hmm2s_metrics['cumulative_return']:+.4%}")
    print(f"  HMM 3-state: Sharpe={hmm3_metrics['annualized_sharpe']:.4f}, CumRet={hmm3_metrics['cumulative_return']:+.4%}")

    return results


# ---------------------------------------------------------------------------
# Stage 4: Multi-seed PPO
# ---------------------------------------------------------------------------


def run_multiseed_ppo(
    window_name: str,
    features_path: Path,
    cutoffs_path: Path,
    seeds: list[int] | None = None,
    resume: bool = False,
) -> dict:
    """Train PPO across multiple seeds and evaluate each on the test split."""
    if seeds is None:
        seeds = SEEDS

    window_dir = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    summary_path = window_dir / "multiseed_results.json"
    latent_path = window_dir / "latent_states.parquet"

    results = []
    completed_seeds = set()
    if resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            results.append(r)
            completed_seeds.add(r["seed"])
        print(f"[PPO] Resuming: {len(completed_seeds)} seeds already done")

    for seed in seeds:
        if seed in completed_seeds:
            print(f"[PPO] Skipping seed {seed} (already done)")
            continue

        seed_dir = window_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = PROJECT_ROOT / "reports" / "figures" / f"window_{window_name}" / f"seed_{seed}"
        figures_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[PPO] Training seed={seed}, lambda={LAMBDA}...")
        t0 = time.time()
        config = PPOConfig(
            total_timesteps=20_000,
            evaluation_frequency=2_000,
            seed=seed,
        )
        result = train_policy(
            features_path=features_path,
            latent_path=latent_path,
            cutoffs_path=cutoffs_path,
            output_directory=seed_dir,
            figures_directory=figures_dir,
            config=config,
            turnover_penalty_lambda=LAMBDA,
            selection_mode="argmax",
        )
        t1 = time.time()

        diagnostics = result["diagnostics"]
        selected_ckpt = Path(result["selected_checkpoint_path"])

        # Test evaluation
        data = load_environment_data(features_path, latent_path, cutoffs_path)
        rl_result = run_rl_test(selected_ckpt, data, cutoffs_path)
        test_metrics = compute_all_metrics(rl_result, f"RL seed={seed}")

        seed_result = {
            "seed": seed,
            "lambda": LAMBDA,
            "selected_checkpoint_timestep": result["selected_checkpoint_timestep"],
            "validation_sharpe": round(diagnostics["selected_validation_sharpe"], 6),
            "test_sharpe": round(test_metrics["annualized_sharpe"], 6),
            "test_max_drawdown": round(test_metrics["max_drawdown"], 6),
            "test_cumulative_return": round(test_metrics["cumulative_return"], 6),
            "test_mean_turnover": round(test_metrics["mean_daily_turnover"], 6),
            "checkpoint_path": result["selected_checkpoint_path"],
            "wall_clock_seconds": round(t1 - t0, 1),
        }
        results.append(seed_result)

        print(f"  Seed {seed}: val_sharpe={seed_result['validation_sharpe']:.4f}, "
              f"test_sharpe={seed_result['test_sharpe']:.4f}, "
              f"cumret={seed_result['test_cumulative_return']:+.4%}, "
              f"time={t1-t0:.1f}s")

        # Save intermediate results
        summary_path.write_text(
            json.dumps({"config": {"lambda": LAMBDA, "seeds": seeds}, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Ensemble evaluation
    ensemble_info = None
    if len(results) >= 2:
        ckpt_paths = [Path(r["checkpoint_path"]) for r in results if Path(r["checkpoint_path"]).is_file()]
        if ckpt_paths:
            policies = []
            for cp in ckpt_paths:
                from stable_baselines3 import PPO as PPOModel
                policies.append(PPOModel.load(str(cp), device="cpu"))
            ensemble = EnsemblePolicy(policies)
            data = load_environment_data(features_path, latent_path, cutoffs_path)
            env, start_idx = make_test_environment(data, cutoffs_path)

            def ensemble_action(obs, step):
                action, _ = ensemble.predict(obs, deterministic=True)
                return np.asarray(action, dtype=np.float64)

            ens_result = rollout(env, start_idx, ensemble_action)
            ens_metrics = compute_all_metrics(ens_result, "Ensemble")
            ensemble_info = {
                "n_policies": len(policies),
                "test_sharpe": round(ens_metrics["annualized_sharpe"], 6),
                "test_max_drawdown": round(ens_metrics["max_drawdown"], 6),
                "test_cumulative_return": round(ens_metrics["cumulative_return"], 6),
                "test_mean_turnover": round(ens_metrics["mean_daily_turnover"], 6),
            }
            print(f"\n  Ensemble ({len(policies)} policies): Sharpe={ensemble_info['test_sharpe']:.4f}")

    # Save final summary
    out = {
        "config": {"lambda": LAMBDA, "seeds": seeds},
        "results": results,
    }
    if ensemble_info:
        out["ensemble"] = ensemble_info
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Print summary table
    print(f"\n{'='*90}")
    print(f"MULTI-SEED RESULTS — {window_name} (lambda={LAMBDA})")
    print(f"{'='*90}")
    print(f"{'Seed':>6}  {'Val Sharpe':>12}  {'Test Sharpe':>12}  {'Test MaxDD':>10}  {'CumRet':>10}  {'Time':>8}")
    print(f"{'-'*90}")
    sharpes = []
    for r in results:
        print(f"{r['seed']:>6}  {r['validation_sharpe']:>12.4f}  {r['test_sharpe']:>12.4f}"
              f"  {r['test_max_drawdown']:>10.4f}  {r['test_cumulative_return']:>+10.4f}"
              f"  {r['wall_clock_seconds']:>7.1f}s")
        sharpes.append(r['test_sharpe'])
    print(f"{'-'*90}")
    print(f"{'Mean':>6}  {'':>12}  {float(np.mean(sharpes)):>12.4f}")
    print(f"{'StdDev':>6}  {'':>12}  {float(np.std(sharpes, ddof=1)):>12.4f}")
    print(f"{'Range':>6}  {'':>12}  {max(sharpes)-min(sharpes):>12.4f}")
    if ensemble_info:
        print(f"{'Ensemble':>6}  {'':>12}  {ensemble_info['test_sharpe']:>12.4f}  {ensemble_info['test_max_drawdown']:>10.4f}")
    print(f"{'='*90}")

    return out


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def run_window(
    window_name: str,
    skip_data: bool = False,
    skip_encoder: bool = False,
    skip_baselines: bool = False,
    skip_ppo: bool = False,
    resume: bool = False,
) -> None:
    """Run the complete pipeline for a single window."""
    if window_name not in WINDOWS:
        raise ValueError(f"Unknown window '{window_name}'; choose from {list(WINDOWS.keys())}")

    cfg = WINDOWS[window_name]
    window_dir = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    features_path = window_dir / "market_features.parquet"
    cutoffs_path = window_dir / "split_cutoffs.json"
    latent_path = window_dir / "latent_states.parquet"

    print(f"\n{'#'*70}")
    print(f"# WINDOW: {window_name.upper()}")
    print(f"# {cfg['description']}")
    print(f"# Data: {cfg['yfinance_start']} to {cfg['yfinance_end']}")
    print(f"{'#'*70}")

    total_t0 = time.time()

    # Stage 0: Data
    if not skip_data:
        csv_path = pull_yfinance_data(window_name, force=not resume)
    else:
        csv_path = PROJECT_ROOT / "data" / "raw" / cfg["csv_name"]

    # Stage 1: Features + splits
    if not skip_data or not features_path.exists():
        features_path, cutoffs_path = run_data_pipeline(window_name, csv_path)
    else:
        print(f"\n[STAGE 1] Using existing features: {features_path}")

    # Stage 2: Encoder
    if not skip_encoder:
        if not latent_path.exists() or not resume:
            latent_path = run_encoder(window_name, features_path, cutoffs_path)
        else:
            print(f"\n[STAGE 2] Using existing latents: {latent_path}")
    else:
        print(f"\n[STAGE 2] Skipped")

    # Stage 3: Baselines
    if not skip_baselines:
        baselines_path = window_dir / "baselines_results.json"
        if not baselines_path.exists() or not resume:
            run_baselines(window_name, features_path, cutoffs_path)
        else:
            print(f"\n[STAGE 3] Using existing baselines: {baselines_path}")
    else:
        print(f"\n[STAGE 3] Skipped")

    # Stage 4: Multi-seed PPO
    if not skip_ppo:
        run_multiseed_ppo(window_name, features_path, cutoffs_path, resume=resume)
    else:
        print(f"\n[STAGE 4] Skipped")

    total_t1 = time.time()
    print(f"\n{'#'*70}")
    print(f"# Window '{window_name}' completed in {total_t1-total_t0:.1f}s ({(total_t1-total_t0)/60:.1f} min)")
    print(f"{'#'*70}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full pipeline on a named evaluation window.")
    parser.add_argument("--window", required=True, choices=list(WINDOWS.keys()), help="Window name.")
    parser.add_argument("--skip-data", action="store_true", help="Skip data pull and pipeline (use existing artifacts).")
    parser.add_argument("--skip-encoder", action="store_true", help="Skip encoder training.")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline evaluation.")
    parser.add_argument("--skip-ppo", action="store_true", help="Skip PPO training.")
    parser.add_argument("--skip-sanity-check", action="store_true", help="Skip adjusted-close sanity check.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing intermediate results.")
    args = parser.parse_args()

    if not args.skip_sanity_check:
        sanity_check_adjusted_close()

    run_window(
        window_name=args.window,
        skip_data=args.skip_data,
        skip_encoder=args.skip_encoder,
        skip_baselines=args.skip_baselines,
        skip_ppo=args.skip_ppo,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
