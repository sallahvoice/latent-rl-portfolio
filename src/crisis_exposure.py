"""Crisis-exposure experiment: A/B/C encoder variants tested on identical OOS windows.

Tests whether the PPO latent-RL failure on the COVID test window stems from the
encoder/policy never having seen an extreme crisis in training:

  A (short history):  existing COVID window  (2018-01-31 -> 2022-06-29)
  B (long, no 2008):  2009-03-10 -> 2022-06-29 (starts just after the crisis trough)
  C (long, + 2008):   2005-02-01 -> 2022-06-29 (includes the 2008 crisis)

The COVID test window (2021-10-29 -> 2022-06-29) is IDENTICAL and untouched in all
three.  B and C are identical from 2009-03-10 onward; the only difference is that
C additionally sees 2005-2009 (2008 crisis + recovery).  This isolates crisis
exposure with the strongest possible control.

Each variant is also evaluated on a normal OOS window (rate-hike test
2024-12-06 -> 2025-06-27) via separate A_norm/B_norm/C_norm feature matrices that
extend to 2025-06-27, so the test is again the final suffix.

Everything is otherwise held fixed: same EncoderConfig, same PPOConfig, same 8
seeds, lambda=0.05, argmax selection, 5 bps costs.  Existing COVID/rate_hike
results are reused unchanged as the A variants and as the HMM/BuyHold references.

Reproducible from:
    python src/crisis_exposure.py
    python src/crisis_exposure.py --skip-training   (analysis only)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from data_pipeline import (
    PipelineConfig,
    clean_and_align,
    engineer_features,
    load_market_data,
)
from encoder import EncoderConfig, build_artifacts, pca_2d
from env import load_environment_data
from evaluate import compute_all_metrics, run_rl_test
from rl_agent import PPOConfig, train_policy, EnsemblePolicy
from baselines import (
    _EQUITY_FRACTIONS,
    HMMPolicy,
    _aggregate_features,
    fit_hmm,
    make_test_environment,
    rollout,
    run_buy_and_hold,
    run_hmm_regime,
)
from latent_shift import mahalanobis_distance, knn_ood_score
from statistical_tests import moving_block_bootstrap_sharpe

PROJECT_ROOT = Path(__file__).parent.parent
TICKERS = ("AAPL", "MSFT", "NVDA", "JPM", "GS", "KO", "PG", "XOM")
SEEDS = [17, 23, 41, 7, 13, 29, 37, 53]
LAMBDA = 0.05

EXTENDED_CSV = PROJECT_ROOT / "data" / "raw" / "yfinance_extended_2005_2025.csv"
EXPERIMENT_DIR = PROJECT_ROOT / "data" / "processed" / "windows" / "crisis_exposure"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "crisis_exposure"

# Fixed, untouched reference windows (the A variants).
COVID_DIR = PROJECT_ROOT / "data" / "processed" / "windows" / "covid"
RATE_HIKE_DIR = PROJECT_ROOT / "data" / "processed" / "windows" / "rate_hike"

# COVID test window boundaries (identical across A/B/C).
COVID_TEST_START = "2021-10-29"
COVID_TEST_END = "2022-06-29"
# Normal OOS (rate-hike) test boundaries (identical across A/B/C variants).
NORM_TEST_START = "2024-12-06"
NORM_TEST_END = "2025-06-27"

# Variant definitions: (name, features start, train end, val start, val end, test start, test end)
VARIANT_SPLITS = {
    "B_covid": {
        "span_start": "2009-03-10", "span_end": "2022-06-29",
        "train_end": "2021-03-03",
        "val_start": "2021-03-04", "val_end": "2021-10-28",
        "test_start": COVID_TEST_START, "test_end": COVID_TEST_END,
        "eval": "covid", "data_source": "yfinance_extended_2005_2025.csv",
    },
    "C_covid": {
        "span_start": "2005-02-01", "span_end": "2022-06-29",
        "train_end": "2021-03-03",
        "val_start": "2021-03-04", "val_end": "2021-10-28",
        "test_start": COVID_TEST_START, "test_end": COVID_TEST_END,
        "eval": "covid", "data_source": "yfinance_extended_2005_2025.csv",
    },
    "B_norm": {
        "span_start": "2009-03-10", "span_end": "2025-06-27",
        "train_end": "2024-05-20",
        "val_start": "2024-05-21", "val_end": "2024-12-05",
        "test_start": NORM_TEST_START, "test_end": NORM_TEST_END,
        "eval": "normal", "data_source": "yfinance_extended_2005_2025.csv",
    },
    "C_norm": {
        "span_start": "2005-02-01", "span_end": "2025-06-27",
        "train_end": "2024-05-20",
        "val_start": "2024-05-21", "val_end": "2024-12-05",
        "test_start": NORM_TEST_START, "test_end": NORM_TEST_END,
        "eval": "normal", "data_source": "yfinance_extended_2005_2025.csv",
    },
}

# Reference (A) window names per eval type -> reuse existing artifacts.
REFERENCE_WINDOW = {"covid": "covid", "normal": "rate_hike"}


# ---------------------------------------------------------------------------
# Stage 1: Build variant feature matrices + split cutoffs
# ---------------------------------------------------------------------------


def build_extended_features() -> pd.DataFrame:
    """Build the full extended feature matrix 2005-02-01 -> 2025-06-27 once."""
    config = PipelineConfig(TICKERS, missing_threshold=0.05, max_forward_fill_days=3)
    market_data = load_market_data(EXTENDED_CSV, TICKERS)
    aligned, metadata = clean_and_align(market_data, config)
    return engineer_features(aligned, metadata["included_tickers"])


def build_variant(features: pd.DataFrame, name: str) -> tuple[Path, Path]:
    """Slice the full feature matrix to a variant's span and write cutoffs."""
    variant_dir = EXPERIMENT_DIR / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    features_path = variant_dir / "market_features.parquet"
    cutoffs_path = variant_dir / "split_cutoffs.json"
    summary_path = variant_dir / "data_summary.json"

    spec = VARIANT_SPLITS[name]
    span = slice(pd.Timestamp(spec["span_start"]), pd.Timestamp(spec["span_end"]))
    sliced = features.loc[span]
    if sliced.empty:
        raise ValueError(f"{name}: empty feature slice for span {spec['span_start']}..{spec['span_end']}")

    positions = {
        "train": (int(sliced.index.get_loc(pd.Timestamp(spec["span_start"]))), int(sliced.index.get_loc(pd.Timestamp(spec["train_end"]))) + 1),
        "validation": (int(sliced.index.get_loc(pd.Timestamp(spec["val_start"]))), int(sliced.index.get_loc(pd.Timestamp(spec["val_end"]))) + 1),
        "test": (int(sliced.index.get_loc(pd.Timestamp(spec["test_start"]))), int(sliced.index.get_loc(pd.Timestamp(spec["test_end"]))) + 1),
    }
    # The encoder requires a gapless partition: train starts at 0, test ends at len.
    assert positions["train"][0] == 0, f"{name}: train must start at position 0"
    assert positions["train"][1] == positions["validation"][0], f"{name}: train/val not adjacent"
    assert positions["validation"][1] == positions["test"][0], f"{name}: val/test not adjacent"
    assert positions["test"][1] == len(sliced), f"{name}: test must be final suffix"

    cutoffs = {
        "method": "custom_crisis_exposure",
        "ratios": None,
        "total_rows": int(len(sliced)),
        "train": {
            "start": sliced.index[positions["train"][0]].date().isoformat(),
            "end": sliced.index[positions["train"][1] - 1].date().isoformat(),
            "rows": positions["train"][1] - positions["train"][0],
        },
        "validation": {
            "start": sliced.index[positions["validation"][0]].date().isoformat(),
            "end": sliced.index[positions["validation"][1] - 1].date().isoformat(),
            "rows": positions["validation"][1] - positions["validation"][0],
        },
        "test": {
            "start": sliced.index[positions["test"][0]].date().isoformat(),
            "end": sliced.index[positions["test"][1] - 1].date().isoformat(),
            "rows": positions["test"][1] - positions["test"][0],
        },
    }
    # Also verify the test window matches the untouched reference boundaries.
    assert cutoffs["test"]["start"] == spec["test_start"]
    assert cutoffs["test"]["end"] == spec["test_end"]

    sliced.to_parquet(features_path, engine="pyarrow")
    cutoffs_path.write_text(json.dumps(cutoffs, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps({"variant": name, "cutoffs": cutoffs}, indent=2) + "\n", encoding="utf-8")
    return features_path, cutoffs_path


# ---------------------------------------------------------------------------
# Stage 2: Encoder
# ---------------------------------------------------------------------------


def run_encoder(name: str, features_path: Path, cutoffs_path: Path) -> Path:
    variant_dir = EXPERIMENT_DIR / name
    latent_path = variant_dir / "latent_states.parquet"
    figures_dir = FIGURES_DIR / name
    figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[STAGE 2] Encoder for '{name}'...", flush=True)
    t0 = time.time()
    cfg = EncoderConfig()
    result = build_artifacts(
        features_path=features_path,
        cutoffs_path=cutoffs_path,
        output_directory=variant_dir,
        figures_directory=figures_dir,
        config=cfg,
        device_name="cpu",
    )
    t1 = time.time()
    print(f"[STAGE 2] Done in {t1-t0:.1f}s; best epoch {result['best_epoch']}, "
          f"train loss {result['final_train_loss']:.6f}, val loss {result['final_validation_loss']:.6f}", flush=True)
    return latent_path


# ---------------------------------------------------------------------------
# Stage 3: Multi-seed PPO (per variant)
# ---------------------------------------------------------------------------


def run_multiseed_ppo(name: str, features_path: Path, cutoffs_path: Path, resume: bool = False) -> dict:
    variant_dir = EXPERIMENT_DIR / name
    summary_path = variant_dir / "multiseed_results.json"
    latent_path = variant_dir / "latent_states.parquet"

    results = []
    completed_seeds = set()
    if resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            results.append(r)
            completed_seeds.add(r["seed"])
        print(f"[PPO] Resuming: {len(completed_seeds)} seeds already done")

    for seed in SEEDS:
        if seed in completed_seeds:
            print(f"[PPO] Skipping seed {seed} (already done)")
            continue
        seed_dir = variant_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = FIGURES_DIR / name / f"seed_{seed}"
        figures_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[PPO] {name} seed={seed}, lambda={LAMBDA}...", flush=True)
        t0 = time.time()
        config = PPOConfig(total_timesteps=20_000, evaluation_frequency=2_000, seed=seed)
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
              f"cumret={seed_result['test_cumulative_return']:+.4%}, time={t1-t0:.1f}s", flush=True)

        summary_path.write_text(
            json.dumps({"config": {"lambda": LAMBDA, "seeds": SEEDS}, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )

    ensemble_info = None
    if len(results) >= 2:
        ckpt_paths = [Path(r["checkpoint_path"]) for r in results if Path(r["checkpoint_path"]).is_file()]
        if ckpt_paths:
            from stable_baselines3 import PPO as PPOModel
            policies = [PPOModel.load(str(cp), device="cpu") for cp in ckpt_paths]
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
            print(f"\n  Ensemble ({len(policies)} policies): Sharpe={ensemble_info['test_sharpe']:.4f}", flush=True)

    out = {"config": {"lambda": LAMBDA, "seeds": SEEDS}, "results": results}
    if ensemble_info:
        out["ensemble"] = ensemble_info
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    sharpes = [r["test_sharpe"] for r in results]
    print(f"{name}: mean test Sharpe = {np.mean(sharpes):.4f} +/- {np.std(sharpes, ddof=1):.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 4: Analysis — paired stats, latent shifts, figures
# ---------------------------------------------------------------------------


def load_reference_results(eval_type: str) -> dict:
    """Load the untouched A-variant (existing covid / rate_hike) results."""
    ref_name = REFERENCE_WINDOW[eval_type]
    ref_dir = COVID_DIR if eval_type == "covid" else RATE_HIKE_DIR
    ms = json.loads((ref_dir / "multiseed_results.json").read_text(encoding="utf-8"))
    bl = json.loads((ref_dir / "baselines_results.json").read_text(encoding="utf-8"))
    return {"name": f"A_{eval_type}", "window": ref_name, "results": ms["results"],
            "ensemble": ms.get("ensemble"), "baselines": bl}


def variant_metrics(name: str) -> dict:
    summary_path = EXPERIMENT_DIR / name / "multiseed_results.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {"name": name, "results": data["results"], "ensemble": data.get("ensemble")}


def paired_test(a: list[float], b: list[float], c: list[float]) -> dict:
    """Paired t-tests on seed-matched cumulative returns / Sharpe values."""
    from scipy import stats
    a, b, c = map(np.asarray, (a, b, c))
    out = {
        "n_seeds": int(len(a)),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_c": round(float(c.mean()), 6),
        "p_a_vs_b": round(float(stats.ttest_rel(a, b).pvalue), 6),
        "p_a_vs_c": round(float(stats.ttest_rel(a, c).pvalue), 6),
        "p_b_vs_c": round(float(stats.ttest_rel(b, c).pvalue), 6),
        "n_better_than_a_b": int(np.sum(b > a)),
        "n_better_than_a_c": int(np.sum(c > a)),
        "n_better_than_b_c": int(np.sum(c > b)),
    }
    return out


def latent_shift_metrics_from(window_name: str) -> dict:
    """Latent shift for an existing reference window (covid / rate_hike)."""
    base = PROJECT_ROOT / "data" / "processed" / "windows" / window_name
    return latent_shift_metrics_dir(base)


def latent_shift_metrics(name: str) -> dict:
    """Train->Test and Val->Test latent shift (Mahalanobis + kNN) for a variant."""
    return latent_shift_metrics_dir(EXPERIMENT_DIR / name)


def latent_shift_metrics_dir(variant_dir: Path) -> dict:
    data = load_environment_data(variant_dir / "market_features.parquet",
                                 variant_dir / "latent_states.parquet",
                                 variant_dir / "split_cutoffs.json")
    latents = data.latent_states
    cutoffs = json.loads((variant_dir / "split_cutoffs.json").read_text(encoding="utf-8"))
    positions = {}
    for split_name in ("train", "validation", "test"):
        start = pd.Timestamp(cutoffs[split_name]["start"])
        end = pd.Timestamp(cutoffs[split_name]["end"])
        positions[split_name] = (int(data.dates.get_loc(start)), int(data.dates.get_loc(end)) + 1)
    train = latents[positions["train"][0]:positions["train"][1]]
    val = latents[positions["validation"][0]:positions["validation"][1]]
    test = latents[positions["test"][0]:positions["test"][1]]

    train_mean = train.mean(axis=0)
    train_cov = np.cov(train, rowvar=False)

    def shift(points: np.ndarray) -> dict:
        mah = np.array([mahalanobis_distance(p, train_mean, train_cov) for p in points])
        knn = knn_ood_score(points, train, 5)
        return {"mean_mahalanobis": round(float(mah.mean()), 4),
                "median_mahalanobis": round(float(np.median(mah)), 4),
                "p90_mahalanobis": round(float(np.quantile(mah, 0.90)), 4),
                "mean_knn_ood": round(float(knn.mean()), 4)}

    return {"train": shift(train), "validation": shift(val), "test": shift(test)}


EVAL_MODELS = {"covid": {"A": "A_covid", "B": "B_covid", "C": "C_covid"},
               "normal": {"A": "A_norm", "B": "B_norm", "C": "C_norm"}}
VARIANT_COLORS = {"A": "tab:blue", "B": "tab:green", "C": "tab:red"}
VARIANT_LINESTYLES = {"A": "-", "B": "--", "C": ":"}


def mahalanobis_matrix(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.pinv(cov)
    d = points - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


def variant_dir_for(eval_type: str, key: str) -> Path:
    if key == "A":
        return COVID_DIR if eval_type == "covid" else RATE_HIKE_DIR
    return EXPERIMENT_DIR / EVAL_MODELS[eval_type][key]


def load_variant_context(eval_type: str, key: str) -> dict:
    """Load data + per-test-day realized vol / latent shift for a variant."""
    d = variant_dir_for(eval_type, key)
    data = load_environment_data(d / "market_features.parquet",
                                 d / "latent_states.parquet",
                                 d / "split_cutoffs.json")
    ms = json.loads((d / "multiseed_results.json").read_text(encoding="utf-8"))
    features = pd.read_parquet(d / "market_features.parquet")
    cutoffs = json.loads((d / "split_cutoffs.json").read_text(encoding="utf-8"))
    test_lo = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    test_hi = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["end"]))) + 1
    vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
    test_vol = features[vol_cols].mean(axis=1).to_numpy()[test_lo:test_hi]
    train = data.latent_states[: data.train_end]
    test_mah = mahalanobis_matrix(data.latent_states[test_lo:test_hi],
                                  train.mean(axis=0), np.cov(train, rowvar=False))
    return {"dir": d, "data": data, "ms": ms, "features": features,
            "cutoffs": d / "split_cutoffs.json", "test_lo": test_lo, "test_hi": test_hi,
            "test_vol": test_vol, "test_mah": test_mah}


def seed_full_metrics(eval_type: str, key: str, ctx: dict | None = None) -> list[dict]:
    """Per-seed test metrics + equity exposure (all-variant, mean and high-vol/high-shift)."""
    ctx = ctx or load_variant_context(eval_type, key)
    hi_vol = float(np.quantile(ctx["test_vol"], 0.66))
    hi_shift = float(np.quantile(ctx["test_mah"], 0.66))
    rows = []
    for r in ctx["ms"]["results"]:
        ckpt = Path(r["checkpoint_path"])
        row = {
            "eval_type": eval_type,
            "variant": EVAL_MODELS[eval_type][key],
            "seed": int(r["seed"]),
            "selected_checkpoint_timestep": r.get("selected_checkpoint_timestep"),
            "validation_sharpe": r.get("validation_sharpe"),
            "test_sharpe": r.get("test_sharpe"),
            "test_cumulative_return": r.get("test_cumulative_return"),
            "test_max_drawdown": r.get("test_max_drawdown"),
            "test_mean_turnover": r.get("test_mean_turnover"),
            "test_sortino": None,
            "test_sharpe_recomputed": None,
            "test_cumulative_return_recomputed": None,
            "test_max_drawdown_recomputed": None,
            "mean_equity_exposure": None,
            "high_vol_equity_exposure": None,
            "high_shift_equity_exposure": None,
        }
        if ckpt.is_file():
            roll = run_rl_test(ckpt, ctx["data"], ctx["cutoffs"])
            m = compute_all_metrics(roll, "RL")
            eq = roll.target_weights[:, :-1].sum(axis=1)
            row["test_sortino"] = m["annualized_sortino"]
            row["test_sharpe_recomputed"] = round(float(m["annualized_sharpe"]), 6)
            row["test_cumulative_return_recomputed"] = round(float(m["cumulative_return"]), 6)
            row["test_max_drawdown_recomputed"] = round(float(m["max_drawdown"]), 6)
            row["mean_equity_exposure"] = round(float(np.mean(eq)), 6)
            row["high_vol_equity_exposure"] = round(float(np.mean(eq[ctx["test_vol"] > hi_vol])), 6)
            row["high_shift_equity_exposure"] = round(float(np.mean(eq[ctx["test_mah"] > hi_shift])), 6)
        rows.append(row)
    return rows


def aggregate_from_rows(rows: list[dict]) -> dict:
    """Mean/median/std/best/worst seed summaries of the canonical (stored) metrics."""
    sharpes = np.asarray([r["test_sharpe"] for r in rows], dtype=float)
    cumrets = np.asarray([r["test_cumulative_return"] for r in rows], dtype=float)
    dds = np.asarray([r["test_max_drawdown"] for r in rows], dtype=float)
    if len(rows) == 0:
        return {}
    best = int(np.argmax(sharpes))
    worst = int(np.argmin(sharpes))
    return {
        "n_seeds": int(len(rows)),
        "mean_test_sharpe": round(float(sharpes.mean()), 6),
        "median_test_sharpe": round(float(np.median(sharpes)), 6),
        "std_test_sharpe": round(float(sharpes.std(ddof=1)), 6),
        "best_seed": int(rows[best]["seed"]),
        "best_seed_sharpe": round(float(sharpes[best]), 6),
        "worst_seed": int(rows[worst]["seed"]),
        "worst_seed_sharpe": round(float(sharpes[worst]), 6),
        "mean_test_cumulative_return": round(float(cumrets.mean()), 6),
        "median_test_cumulative_return": round(float(np.median(cumrets)), 6),
        "mean_test_max_drawdown": round(float(dds.mean()), 6),
        "median_test_max_drawdown": round(float(np.median(dds)), 6),
        "mean_test_mean_turnover": round(float(np.mean([r["test_mean_turnover"] for r in rows])), 6),
        "mean_mean_equity_exposure": round(float(np.nanmean([r["mean_equity_exposure"] for r in rows])), 6),
        "mean_high_vol_equity_exposure": round(float(np.nanmean([r["high_vol_equity_exposure"] for r in rows])), 6),
        "mean_high_shift_equity_exposure": round(float(np.nanmean([r["high_shift_equity_exposure"] for r in rows])), 6),
    }


def ensemble_rollout(eval_type: str, key: str, ctx: dict | None = None) -> RolloutResult | None:
    """Deterministic ensemble rollout over the test window (all preserved checkpoints)."""
    from stable_baselines3 import PPO as PPOModel
    ctx = ctx or load_variant_context(eval_type, key)
    ckpts = [Path(r["checkpoint_path"]) for r in ctx["ms"]["results"] if Path(r["checkpoint_path"]).is_file()]
    if len(ckpts) < 2:
        return None
    policies = [PPOModel.load(str(cp), device="cpu") for cp in ckpts]
    ensemble = EnsemblePolicy(policies)
    env, start = make_test_environment(ctx["data"], ctx["cutoffs"])

    def ensemble_action(obs, step):
        action, _ = ensemble.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    return rollout(env, start, ensemble_action)


def exposure_by_volatility(eval_type: str, key: str, ctx: dict | None = None) -> dict:
    """Bucket test days by realized-vol and latent-shift terciles; report policy exposure."""
    ctx = ctx or load_variant_context(eval_type, key)
    test_vol, test_mah = ctx["test_vol"], ctx["test_mah"]
    eq_all, ret_all = [], []
    for r in ctx["ms"]["results"]:
        ckpt = Path(r["checkpoint_path"])
        if not ckpt.is_file():
            continue
        roll = run_rl_test(ckpt, ctx["data"], ctx["cutoffs"])
        eq_all.append(roll.target_weights[:, :-1].sum(axis=1))
        ret_all.append(roll.net_returns)
    eq = np.mean(np.vstack(eq_all), axis=0) if eq_all else np.zeros(len(test_vol))
    ret = np.mean(np.vstack(ret_all), axis=0) if ret_all else np.zeros(len(test_vol))

    def tercile_masks(x: np.ndarray) -> list[np.ndarray]:
        q = np.quantile(x, [1 / 3, 2 / 3])
        return [x <= q[0], (x > q[0]) & (x <= q[1]), x > q[1]]

    out = {"variant": EVAL_MODELS[eval_type][key], "eval_type": eval_type,
           "vol_buckets": {}, "latent_shift_buckets": {}}
    for label, m in zip(("low", "mid", "high"), tercile_masks(test_vol)):
        out["vol_buckets"][label] = {
            "n_days": int(m.sum()),
            "mean_realized_vol": round(float(test_vol[m].mean()), 6),
            "mean_equity_exposure": round(float(eq[m].mean()), 6),
            "mean_daily_net_return": round(float(ret[m].mean()), 6),
        }
    for label, m in zip(("low", "mid", "high"), tercile_masks(test_mah)):
        out["latent_shift_buckets"][label] = {
            "n_days": int(m.sum()),
            "mean_mahalanobis": round(float(test_mah[m].mean()), 6),
            "mean_equity_exposure": round(float(eq[m].mean()), 6),
            "mean_daily_net_return": round(float(ret[m].mean()), 6),
        }
    return out


def seed_bootstrap_ci(values: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Bootstrap CI of the mean of a per-seed statistic (resample seeds with replacement)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return {"n_seeds": int(len(values)), "mean": round(float(values.mean()), 6),
            "ci_2.5": round(float(np.percentile(draws, 2.5)), 6),
            "ci_97.5": round(float(np.percentile(draws, 97.5)), 6)}


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Paired seed bootstrap of mean(b - a) with empirical two-sided p-value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = np.mean(b[idx] - a[idx])
    p = float(np.mean(diffs <= 0.0)) if diffs.mean() > 0.0 else float(np.mean(diffs >= 0.0))
    return {"n_seeds": n, "mean_diff": round(float(diffs.mean()), 6),
            "ci_2.5": round(float(np.percentile(diffs, 2.5)), 6),
            "ci_97.5": round(float(np.percentile(diffs, 97.5)), 6),
            "p_value": round(2.0 * min(p, 1.0 - p), 6)}


def covid_baseline_returns() -> dict[str, np.ndarray]:
    """Daily test returns for B&H + HMM hard/soft baselines on the COVID window."""
    d = variant_dir_for("covid", "A")
    data = load_environment_data(d / "market_features.parquet",
                                 d / "latent_states.parquet",
                                 d / "split_cutoffs.json")
    features = pd.read_parquet(d / "market_features.parquet")
    cutoffs = d / "split_cutoffs.json"
    cut = json.loads(cutoffs.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cut["test"]["start"])))
    out = {}
    bh = run_buy_and_hold(data, cutoffs)
    out["Buy & Hold"] = bh.net_returns
    for ns in (2, 3, 4):
        rl, _ = run_hmm_regime(data=data, features=features, cutoffs_path=cutoffs,
                               n_states=ns, random_state=42)
        out[f"HMM {ns}-state hard"] = rl.net_returns
    for ns in (2, 3, 4):
        hmm = fit_hmm(features=features, tickers=data.tickers, train_end=data.train_end,
                      n_states=ns, random_state=42)
        state_eq = np.empty(ns)
        for rank_i, state_i in enumerate(hmm.vol_rank):
            state_eq[state_i] = float(_EQUITY_FRACTIONS[ns][rank_i])
        env, start = make_test_environment(data, cutoffs)
        pol = HMMPolicy(hmm, features, data.tickers, test_start_pos)
        res = rollout(env, start, lambda obs, step, p=pol, w=state_eq: p.allocate_soft(obs, step, w))
        out[f"HMM {ns}-state soft"] = res.net_returns
    return out


def make_figures(summary: dict) -> None:
    """Render the 8 required crisis-exposure figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ FIG 1
    # Historical training windows with the 2008 crisis shaded
    fig, ax = plt.subplots(figsize=(10, 4.5))
    y_ticks, y_labels = [], []
    for eval_type in ("covid", "normal"):
        for key in ("A", "B", "C"):
            d = variant_dir_for(eval_type, key)
            cut = json.loads((d / "split_cutoffs.json").read_text(encoding="utf-8"))
            t0 = pd.Timestamp(cut["train"]["start"])
            t1 = pd.Timestamp(cut["train"]["end"])
            y = len(y_ticks)
            ax.barh(y, width=(t1 - t0).days, left=pd.Timestamp(t0).toordinal(),
                    color=VARIANT_COLORS[key], alpha=0.8, height=0.55)
            y_ticks.append(y)
            y_labels.append(f"{EVAL_MODELS[eval_type][key]} (train {t0.date()}->{t1.date()})")
    ax.axvspan(pd.Timestamp("2007-12-01").toordinal(), pd.Timestamp("2009-03-09").toordinal(),
               color="red", alpha=0.15, label="2008 GFC")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlim(pd.Timestamp("2005-01-01").toordinal(), pd.Timestamp("2025-06-27").toordinal())
    ax.set_xticks([pd.Timestamp(y, 1, 1).toordinal() for y in range(2005, 2026, 2)])
    ax.set_xticklabels([str(y) for y in range(2005, 2026, 2)])
    ax.set_xlabel("Year")
    ax.set_title("Training windows by variant (COVID test 2021-10-29 -> 2022-06-29 untouched)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_training_windows.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ------------------------------------------------------------------ FIG 2
    # Latent PCA: A/B/C with the COVID test highlighted
    from sklearn.decomposition import PCA
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    for ax, key in zip(axes, ("A", "B", "C")):
        d = variant_dir_for("covid", key)
        data = load_environment_data(d / "market_features.parquet",
                                     d / "latent_states.parquet",
                                     d / "split_cutoffs.json")
        cut = json.loads((d / "split_cutoffs.json").read_text(encoding="utf-8"))
        pos = {}
        for s in ("train", "validation", "test"):
            pos[s] = (int(data.dates.get_loc(pd.Timestamp(cut[s]["start"]))),
                      int(data.dates.get_loc(pd.Timestamp(cut[s]["end"]))) + 1)
        pca = PCA(n_components=2).fit(data.latent_states)
        proj = pca.transform(data.latent_states)
        ax.scatter(proj[pos["train"][0]:pos["train"][1], 0], proj[pos["train"][0]:pos["train"][1], 1],
                   s=6, c="tab:gray", alpha=0.4, label="train")
        ax.scatter(proj[pos["validation"][0]:pos["validation"][1], 0], proj[pos["validation"][0]:pos["validation"][1], 1],
                   s=6, c="gold", alpha=0.6, label="validation")
        ax.scatter(proj[pos["test"][0]:pos["test"][1], 0], proj[pos["test"][0]:pos["test"][1], 1],
                   s=10, c="tab:red", label="COVID test")
        ax.set_title(f"{key} ({EVAL_MODELS['covid'][key]})", color=VARIANT_COLORS[key])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Latent representation PCA (COVID test highlighted)")
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_latent_pca.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ----------------------------------------------------------- FIGS 3 & 4
    # Train->Test and Val->Test Mahalanobis shift (COVID eval)
    ls_data = {}
    for key in ("A", "B", "C"):
        if key == "A":
            ls_data[key] = latent_shift_metrics_from(REFERENCE_WINDOW["covid"])
        else:
            ls_data[key] = latent_shift_metrics(EVAL_MODELS["covid"][key])
    for metric, fname, title in (
        ("mean_mahalanobis", "crisis_exposure_mahalanobis_train_test.png", "Latent shift: TRAIN -> COVID test"),
        ("validation", "crisis_exposure_mahalanobis_val_test.png", "Latent shift: VALIDATION -> COVID test"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        keys = ("A", "B", "C")
        if metric == "validation":
            vals = [ls_data[k]["test"]["mean_mahalanobis"] for k in keys]
            colors = [VARIANT_COLORS[k] for k in keys]
        else:
            vals = [ls_data[k]["test"]["mean_mahalanobis"] for k in keys]
            colors = [VARIANT_COLORS[k] for k in keys]
        bars = ax.bar(keys, vals, color=colors, alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
        ax.set_ylabel("Mean Mahalanobis distance (test days vs train)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        out = FIGURES_DIR / fname
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved figure -> {out}")

    # ------------------------------------------------------------------ FIG 5
    # Realized volatility vs mean equity exposure (COVID eval, A/B/C)
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in ("A", "B", "C"):
        d = variant_dir_for("covid", key)
        features = pd.read_parquet(d / "market_features.parquet")
        cut = json.loads((d / "split_cutoffs.json").read_text(encoding="utf-8"))
        data = load_environment_data(d / "market_features.parquet",
                                     d / "latent_states.parquet",
                                     d / "split_cutoffs.json")
        test_lo = int(data.dates.get_loc(pd.Timestamp(cut["test"]["start"])))
        test_hi = int(data.dates.get_loc(pd.Timestamp(cut["test"]["end"]))) + 1
        vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
        test_vol = features[vol_cols].mean(axis=1).to_numpy()[test_lo:test_hi]
        ms = json.loads((d / "multiseed_results.json").read_text(encoding="utf-8"))
        eq_all = []
        for r in ms["results"]:
            ckpt = Path(r["checkpoint_path"])
            if ckpt.is_file():
                roll = run_rl_test(ckpt, data, d / "split_cutoffs.json")
                eq_all.append(roll.target_weights[:, :-1].sum(axis=1))
        eq = np.mean(np.vstack(eq_all), axis=0) if eq_all else np.zeros(len(test_vol))
        qs = np.quantile(test_vol, np.linspace(0, 1, 6))
        bin_vol, bin_eq = [], []
        for i in range(5):
            m = (test_vol > qs[i]) & (test_vol <= qs[i + 1])
            if i == 0:
                m = test_vol <= qs[1]
            if m.sum() > 0:
                bin_vol.append(test_vol[m].mean())
                bin_eq.append(eq[m].mean())
        ax.plot(bin_vol, bin_eq, marker="o", linestyle=VARIANT_LINESTYLES[key],
                color=VARIANT_COLORS[key], label=f"{key} ({EVAL_MODELS['covid'][key]})")
    ax.axhline(1.0, color="black", ls=":", lw=1.0, label="Buy & Hold (100% equity)")
    ax.set_xlabel("Mean realized volatility (20d, test-day quintile)")
    ax.set_ylabel("Mean PPO equity exposure (8 seeds)")
    ax.set_title("Policy equity exposure vs market volatility during COVID test")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_vol_vs_exposure.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ------------------------------------------------------------------ FIG 6
    # COVID equity curves: A/B/C ensembles + HMM baselines + B&H
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key in ("A", "B", "C"):
        ens = ensemble_rollout("covid", key)
        if ens is None:
            continue
        equity = np.cumprod(1.0 + ens.net_returns)
        ax.plot(np.arange(len(equity)), equity, VARIANT_LINESTYLES[key], color=VARIANT_COLORS[key],
                label=f"{key} ensemble (8 seeds, Sharpe={summary['references']['covid']['ensemble']['test_sharpe'] if key == 'A' else summary['variants'][EVAL_MODELS['covid'][key]]['ensemble'].get('test_sharpe', float('nan')):.2f})")
    for name, rets in covid_baseline_returns().items():
        equity = np.cumprod(1.0 + rets)
        ax.plot(np.arange(len(equity)), equity, ls="-.", lw=1.2, label=name)
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_title("COVID test-window equity curves (A/B/C ensembles + HMM baselines + B&H)")
    ax.set_xlabel("Trading day in test window")
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_equity_covid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ----------------------------------------------------------- FIG 6b (normal)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key in ("A", "B", "C"):
        d = variant_dir_for("normal", key)
        data = load_environment_data(d / "market_features.parquet",
                                     d / "latent_states.parquet",
                                     d / "split_cutoffs.json")
        ms = json.loads((d / "multiseed_results.json").read_text(encoding="utf-8"))
        curves = []
        for r in ms["results"]:
            ckpt = Path(r["checkpoint_path"])
            if ckpt.is_file():
                roll = run_rl_test(ckpt, data, d / "split_cutoffs.json")
                curves.append(np.cumprod(1.0 + roll.net_returns))
        if curves:
            med = np.median(np.vstack(curves), axis=0)
            ax.plot(np.arange(len(med)), med, VARIANT_LINESTYLES[key], color=VARIANT_COLORS[key],
                    label=f"{key} median of {len(curves)} seeds")
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_title("Normal OOS (rate-hike) test-window equity curves (A/B/C median)")
    ax.set_xlabel("Trading day in test window")
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_equity_normal.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ------------------------------------------------------------------ FIG 7
    # Seed distribution of COVID test Sharpe (A/B/C)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    data_box, labels = [], []
    for key in ("A", "B", "C"):
        rows = summary["per_seed"]["covid"][key]
        sharpes = [r["test_sharpe"] for r in rows]
        data_box.append(sharpes)
        labels.append(f"{key}\n({EVAL_MODELS['covid'][key]})")
        rng = np.random.default_rng(1234 + ord(key))
        ax.scatter(np.random.normal(len(labels) - 1, 0.06, size=len(sharpes)), sharpes,
                   color=VARIANT_COLORS[key], zorder=3, s=35)
    ax.boxplot(data_box, labels=labels, widths=0.45, patch_artist=True,
               boxprops=dict(alpha=0.6))
    for patch, key in zip(ax.patches, ("A", "B", "C")):
        patch.set_facecolor(VARIANT_COLORS[key])
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    ax.set_ylabel("COVID test Sharpe ratio")
    ax.set_title("Per-seed COVID test Sharpe by variant (8 seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_seed_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # ------------------------------------------------------------------ FIG 8
    # Drawdown comparison (COVID eval): A/B/C mean max DD + baselines
    fig, ax = plt.subplots(figsize=(8, 5))
    keys, vals, colors = [], [], []
    for key in ("A", "B", "C"):
        agg = summary["aggregate"]["covid"][key]
        keys.append(f"{key} ({EVAL_MODELS['covid'][key]})")
        vals.append(agg["mean_test_max_drawdown"])
        colors.append(VARIANT_COLORS[key])
    bl = summary["references"]["covid"]["baselines"]
    for label, blk in (("Buy & Hold", bl["buy_and_hold"]),
                       ("HMM 2-state", bl["hmm_2state"]),
                       ("HMM 2-state soft", bl["hmm_2state_soft"]),
                       ("HMM 3-state", bl["hmm_3state"])):
        keys.append(label)
        vals.append(blk["max_drawdown"])
        colors.append("tab:orange")
    bars = ax.bar(np.arange(len(keys)), vals, color=colors, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylabel("Max drawdown (COVID test)")
    ax.set_title("COVID test max drawdown: A/B/C (mean of seeds) vs baselines")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIGURES_DIR / "crisis_exposure_drawdown.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")


def run_analysis() -> dict:
    """Load all results, compute per-seed/exposure/bootstrap stats, render figures."""
    print("\n" + "=" * 90, flush=True)
    print("STAGE 4: ANALYSIS", flush=True)
    print("=" * 90, flush=True)

    summary = {"variants": {}, "references": {}, "stats": {},
               "per_seed": {}, "aggregate": {}, "exposure_by_volatility": {},
               "bootstrap": {}, "generalization": {}}

    for eval_type, models in EVAL_MODELS.items():
        ref = load_reference_results(eval_type)
        summary["references"][eval_type] = {
            "name": ref["name"], "window": ref["window"],
            "results": ref["results"], "ensemble": ref["ensemble"],
            "baselines": ref["baselines"],
        }
        summary["per_seed"][eval_type] = {}
        summary["aggregate"][eval_type] = {}
        variants = {}
        for key, name in models.items():
            if key == "A":
                metrics = {"name": name, "results": ref["results"],
                           "ensemble": ref["ensemble"], "eval": eval_type}
                summary["references"][eval_type]["latent_shift"] = latent_shift_metrics_from(
                    REFERENCE_WINDOW[eval_type])
            else:
                metrics = variant_metrics(name)
                metrics["eval"] = eval_type
                summary["variants"][name] = metrics
            variants[key] = metrics
            if key != "A":
                summary["variants"][name]["latent_shift"] = latent_shift_metrics(name)

            rows = seed_full_metrics(eval_type, key)
            summary["per_seed"][eval_type][key] = rows
            summary["aggregate"][eval_type][key] = aggregate_from_rows(rows)
            agg = summary["aggregate"][eval_type][key]
            print(f"\n  [{eval_type}] {name}: test Sharpe = {agg['mean_test_sharpe']:.4f} "
                  f"+/- {agg['std_test_sharpe']:.4f} (mean of {agg['n_seeds']} seeds), "
                  f"MaxDD = {agg['mean_test_max_drawdown']:.4%}")

        def extract(variant_metrics: dict, field: str) -> list[float]:
            return [r[field] for r in variant_metrics["results"]]

        stats = {
            "cumulative_return": paired_test(
                extract(variants["A"], "test_cumulative_return"),
                extract(variants["B"], "test_cumulative_return"),
                extract(variants["C"], "test_cumulative_return"),
            ),
            "sharpe": paired_test(
                extract(variants["A"], "test_sharpe"),
                extract(variants["B"], "test_sharpe"),
                extract(variants["C"], "test_sharpe"),
            ),
        }
        summary["stats"][eval_type] = stats
        print(f"  Paired stats [{eval_type}]:")
        for field, st in stats.items():
            print(f"    {field}: A={st['mean_a']:.4f} B={st['mean_b']:.4f} C={st['mean_c']:.4f} "
                  f"| p(A,B)={st['p_a_vs_b']:.4f} p(A,C)={st['p_a_vs_c']:.4f} p(B,C)={st['p_b_vs_c']:.4f}")

        if eval_type == "covid":
            summary["exposure_by_volatility"][eval_type] = {}
            for key in ("A", "B", "C"):
                summary["exposure_by_volatility"][eval_type][key] = exposure_by_volatility(eval_type, key)

            # Bootstrap: per-seed Sharpe CIs + paired seed differences
            sharpes = {key: [r["test_sharpe"] for r in summary["per_seed"][eval_type][key]]
                       for key in ("A", "B", "C")}
            cumrets = {key: [r["test_cumulative_return"] for r in summary["per_seed"][eval_type][key]]
                       for key in ("A", "B", "C")}
            boot = {
                "seed_sharpe_ci": {key: seed_bootstrap_ci(sharpes[key]) for key in ("A", "B", "C")},
                "paired_seed_sharpe_diff": {
                    "C_minus_A": paired_bootstrap_diff(sharpes["A"], sharpes["C"]),
                    "B_minus_A": paired_bootstrap_diff(sharpes["A"], sharpes["B"]),
                    "C_minus_B": paired_bootstrap_diff(sharpes["B"], sharpes["C"]),
                },
                "paired_seed_cumret_diff": {
                    "C_minus_A": paired_bootstrap_diff(cumrets["A"], cumrets["C"]),
                    "B_minus_A": paired_bootstrap_diff(cumrets["A"], cumrets["B"]),
                    "C_minus_B": paired_bootstrap_diff(cumrets["B"], cumrets["C"]),
                },
            }
            # Moving-block bootstrap on ensemble daily returns
            for key in ("A", "B", "C"):
                ens = ensemble_rollout("covid", key)
                if ens is not None:
                    boot[f"ensemble_{key}_moving_block_sharpe"] = {
                        "mean": round(float(np.sqrt(252) * ens.net_returns.mean() / ens.net_returns.std(ddof=1)), 6),
                        "ci_2.5": round(float(np.percentile(
                            moving_block_bootstrap_sharpe(ens.net_returns, n_boot=2000, block_size=5, seed=0), 2.5)), 6),
                        "ci_97.5": round(float(np.percentile(
                            moving_block_bootstrap_sharpe(ens.net_returns, n_boot=2000, block_size=5, seed=0), 97.5)), 6),
                    }
            summary["bootstrap"][eval_type] = boot
            print(f"  Bootstrap [covid]: mean test Sharpe CI A={boot['seed_sharpe_ci']['A']['ci_2.5']:.2f}-"
                  f"{boot['seed_sharpe_ci']['A']['ci_97.5']:.2f} "
                  f"B={boot['seed_sharpe_ci']['B']['ci_2.5']:.2f}-{boot['seed_sharpe_ci']['B']['ci_97.5']:.2f} "
                  f"C={boot['seed_sharpe_ci']['C']['ci_2.5']:.2f}-{boot['seed_sharpe_ci']['C']['ci_97.5']:.2f}")
            for label, diff in boot["paired_seed_sharpe_diff"].items():
                print(f"    {label}: {diff['mean_diff']:+.4f} (95% CI {diff['ci_2.5']:.4f}..{diff['ci_97.5']:.4f}, "
                      f"p={diff['p_value']:.4f})")

    # Generalization table: COVID OOS vs normal OOS per variant
    for eval_type in ("covid", "normal"):
        summary["generalization"][eval_type] = {
            key: summary["aggregate"][eval_type][key] for key in ("A", "B", "C")
        }

    # Machine-readable artifacts
    (EXPERIMENT_DIR / "per_seed_results.json").write_text(
        json.dumps(summary["per_seed"], indent=2) + "\n", encoding="utf-8")
    (EXPERIMENT_DIR / "aggregate_results.json").write_text(
        json.dumps(summary["aggregate"], indent=2) + "\n", encoding="utf-8")
    latent_out = {"covid": {key: (summary["references"]["covid"].get("latent_shift") if key == "A"
                                  else summary["variants"][EVAL_MODELS["covid"][key]].get("latent_shift"))
                            for key in ("A", "B", "C")},
                  "normal": {key: (summary["references"]["normal"].get("latent_shift") if key == "A"
                                   else summary["variants"][EVAL_MODELS["normal"][key]].get("latent_shift"))
                            for key in ("A", "B", "C")}}
    (EXPERIMENT_DIR / "latent_shift_results.json").write_text(
        json.dumps(latent_out, indent=2) + "\n", encoding="utf-8")
    (EXPERIMENT_DIR / "exposure_by_volatility.json").write_text(
        json.dumps(summary["exposure_by_volatility"], indent=2) + "\n", encoding="utf-8")
    (EXPERIMENT_DIR / "bootstrap_results.json").write_text(
        json.dumps(summary["bootstrap"], indent=2) + "\n", encoding="utf-8")
    (EXPERIMENT_DIR / "generalization_table.json").write_text(
        json.dumps(summary["generalization"], indent=2) + "\n", encoding="utf-8")

    out_path = EXPERIMENT_DIR / "crisis_exposure_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    make_figures(summary)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Crisis-exposure A/B/C encoder experiment.")
    parser.add_argument("--skip-training", action="store_true", help="Skip encoder+PPO training; analysis only.")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip the analysis stage.")
    parser.add_argument("--resume", action="store_true", help="Resume partially-completed PPO runs.")
    args = parser.parse_args()

    features = build_extended_features()
    print(f"[DATA] Extended features: {features.index.min().date()} -> {features.index.max().date()}, "
          f"{len(features)} rows", flush=True)

    for name in VARIANT_SPLITS:
        features_path, cutoffs_path = build_variant(features, name)
        cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
        print(f"[VARIANT] {name}: span {cutoffs['train']['start']} -> {cutoffs['test']['end']}, "
              f"train {cutoffs['train']['rows']} rows, val {cutoffs['validation']['rows']}, "
              f"test {cutoffs['test']['rows']}", flush=True)

    if not args.skip_training:
        for name in VARIANT_SPLITS:
            features_path = EXPERIMENT_DIR / name / "market_features.parquet"
            cutoffs_path = EXPERIMENT_DIR / name / "split_cutoffs.json"
            latent_path = EXPERIMENT_DIR / name / "latent_states.parquet"
            if not latent_path.exists() or not args.resume:
                run_encoder(name, features_path, cutoffs_path)
            else:
                print(f"[STAGE 2] Using existing latents for {name}")
            run_multiseed_ppo(name, features_path, cutoffs_path, resume=args.resume)
    else:
        print("[STAGE 2/3] Training skipped")

    if not args.skip_analysis:
        run_analysis()


if __name__ == "__main__":
    main()