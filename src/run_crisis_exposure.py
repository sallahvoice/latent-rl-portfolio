"""Crisis-exposure experiment runner: A/B/C encoder variants on the COVID test window.

Trains three LSTM-encoder variants that differ only in *historical training
history*, then evaluates each on the identical, untouched COVID test window
(2021-10-29 -> 2022-06-29, 167 trading days):

  A  short_history  existing short-history encoder window   (2018-01-31 -> 2022-06-29)
  B  long_normal    long history WITHOUT the 2008 crisis    (2009-03-10 -> 2022-06-29)
  C  long_crisis    long history WITH the 2008 crisis       (2005-02-01 -> 2022-06-29)

All three share the same validation window (2021-03-04 -> 2021-10-28) and test
window.  B and C are identical from 2009-03-10 onward; the only difference is
that C additionally sees 2005-2009 (the 2008 crisis + recovery).  This isolates
the *explicit crisis-exposure effect* (B vs C) from the *more-historical-data
effect* (A vs B) with the strongest possible control.

No COVID-test information (any date >= 2021-10-29) ever enters encoder training,
feature standardization, HMM fitting, PPO training, checkpoint selection, or
hyperparameter selection.  The split is strictly chronological and gapless, the
encoder scaler is fit on the train split only, the HMM is fit on train rows only,
and PPO trains on train latents with validation-only checkpoint selection.

Everything else is held fixed: :class:`encoder.EncoderConfig` defaults,
:class:`rl_agent.PPOConfig` defaults, lambda = 0.05, the fixed 8 seeds
(7, 13, 17, 23, 29, 37, 41, 53), argmax checkpoint selection, and 5 bps costs.

Stages (CLI subcommands)
------------------------
  prepare   build the extended feature matrix + per-variant splits (resumable)
  encoder   train the LSTM encoder for one or all variants (resumable, --device)
  ppo       run 8-seed PPO training for one or all variants (resumable, --device)
  eval      COVID test-window evaluation (per-seed, ensemble, HMM/B&H baselines)
  latent    latent Mahalanobis / kNN shift diagnostics (train-only reference)
  exposure  volatility-vs-equity-exposure analysis on the COVID test window
  report    cross-variant statistics + figures (no final conclusions written)

Example commands (Colab GPU):
    python src/run_crisis_exposure.py prepare
    python src/run_crisis_exposure.py encoder --variant all --device cuda
    python src/run_crisis_exposure.py ppo --variant long_crisis --device cuda
    python src/run_crisis_exposure.py ppo --variant all --device cuda --resume
    python src/run_crisis_exposure.py eval --variant all
    python src/run_crisis_exposure.py latent --variant all
    python src/run_crisis_exposure.py exposure --variant all
    python src/run_crisis_exposure.py report

Output directories
------------------
  data/processed/windows/short_history/   (A)
  data/processed/windows/long_normal/     (B)
  data/processed/windows/long_crisis/     (C)
  data/processed/windows/crisis_exposure/ (cross-variant summary, prefixed run_abc_*)
  reports/figures/crisis_exposure/        (figures, prefixed run_abc_*)

Existing experiment artifacts (windows/covid, windows/rate_hike,
windows/crisis_exposure/B_* etc.) are never modified.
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

from data_pipeline import (  # noqa: E402
    PipelineConfig,
    build_summary,
    clean_and_align,
    engineer_features,
    load_market_data,
)
from encoder import EncoderConfig, build_artifacts  # noqa: E402
from env import load_environment_data  # noqa: E402
from evaluate import compute_all_metrics, run_rl_test  # noqa: E402
from rl_agent import PPOConfig, EnsemblePolicy, train_policy  # noqa: E402
from baselines import (  # noqa: E402
    _EQUITY_FRACTIONS,
    HMMPolicy,
    _aggregate_features,
    fit_hmm,
    make_test_environment,
    rollout,
    run_buy_and_hold,
    run_hmm_regime,
)
from statistical_tests import moving_block_bootstrap_sharpe  # noqa: E402

PROJECT_ROOT = Path(__file__).parent.parent
TICKERS = ("AAPL", "MSFT", "NVDA", "JPM", "GS", "KO", "PG", "XOM")
SEEDS = [7, 13, 17, 23, 29, 37, 41, 53]
LAMBDA = 0.05

EXTENDED_CSV = PROJECT_ROOT / "data" / "raw" / "yfinance_extended_2005_2025.csv"
WINDOWS_ROOT = PROJECT_ROOT / "data" / "processed" / "windows"
EXPERIMENT_ROOT = WINDOWS_ROOT / "crisis_exposure"
FIGURES_ROOT = PROJECT_ROOT / "reports" / "figures" / "crisis_exposure"

# COVID test window (identical and untouched in A/B/C).
COVID_TEST_START = "2021-10-29"
COVID_TEST_END = "2022-06-29"
# Validation window (identical in A/B/C).
VAL_START = "2021-03-04"
VAL_END = "2021-10-28"
# Train end for every variant (kept identical across A/B/C).
TRAIN_END = "2021-03-03"

# Exact, data-verified split definitions.  span_start is the first row of the
# variant's feature matrix (position 0); span_end equals COVID_TEST_END so the
# test split is the final suffix (a requirement of the gapless encoder split).
# These dates are verified against data/raw/yfinance_extended_2005_2025.csv:
#   2005-02-01 is the earliest post-warmup feature date,
#   2009-03-10 is the first trading day after the 2008 crisis trough (2009-03-09).
VARIANT_SPLITS = {
    "short_history": {
        "label": "A",
        "span_start": "2018-01-31", "span_end": COVID_TEST_END,
        "train_start": "2018-01-31", "train_end": TRAIN_END,
        "val_start": VAL_START, "val_end": VAL_END,
        "test_start": COVID_TEST_START, "test_end": COVID_TEST_END,
        "description": "existing short-history encoder window (includes the March-2020 COVID crash)",
    },
    "long_normal": {
        "label": "B",
        "span_start": "2009-03-10", "span_end": COVID_TEST_END,
        "train_start": "2009-03-10", "train_end": TRAIN_END,
        "val_start": VAL_START, "val_end": VAL_END,
        "test_start": COVID_TEST_START, "test_end": COVID_TEST_END,
        "description": "long history WITHOUT the 2008 crisis (starts just after the trough)",
    },
    "long_crisis": {
        "label": "C",
        "span_start": "2005-02-01", "span_end": COVID_TEST_END,
        "train_start": "2005-02-01", "train_end": TRAIN_END,
        "val_start": VAL_START, "val_end": VAL_END,
        "test_start": COVID_TEST_START, "test_end": COVID_TEST_END,
        "description": "long history WITH the 2008 crisis (earliest feasible feature date)",
    },
}

VARIANT_NAMES = tuple(VARIANT_SPLITS.keys())
VARIANT_COLORS = {"A": "tab:blue", "B": "tab:green", "C": "tab:red"}
VARIANT_LINESTYLES = {"A": "-", "B": "--", "C": ":"}


# ---------------------------------------------------------------------------
# Stage 1: prepare — extended features + per-variant splits
# ---------------------------------------------------------------------------


def build_extended_features() -> pd.DataFrame:
    """Build the full extended feature matrix (2005-02-01 -> 2025-06-27) once."""
    config = PipelineConfig(TICKERS, missing_threshold=0.05, max_forward_fill_days=3)
    market_data = load_market_data(EXTENDED_CSV, TICKERS)
    aligned, metadata = clean_and_align(market_data, config)
    return engineer_features(aligned, metadata["included_tickers"])


def _expected_cutoffs(name: str, index: pd.DatetimeIndex) -> dict[str, object]:
    """Build the exact split cutoffs dict a variant *must* have."""
    spec = VARIANT_SPLITS[name]
    train_start_pos = int(index.get_loc(pd.Timestamp(spec["train_start"])))
    train_end_pos = int(index.get_loc(pd.Timestamp(spec["train_end"])))
    val_end_pos = int(index.get_loc(pd.Timestamp(spec["val_end"])))
    test_start_pos = int(index.get_loc(pd.Timestamp(spec["test_start"])))
    total = int(len(index))
    # Gapless partition: train starts at 0, test ends at len(index).
    assert train_start_pos == 0
    assert train_end_pos + 1 == int(index.get_loc(pd.Timestamp(spec["val_start"])))
    assert int(index.get_loc(pd.Timestamp(spec["val_end"]))) + 1 == test_start_pos
    assert int(index.get_loc(pd.Timestamp(spec["test_end"]))) + 1 == total

    def block(s: str, e: str) -> dict[str, object]:
        start, end = int(index.get_loc(pd.Timestamp(s))), int(index.get_loc(pd.Timestamp(e)))
        return {"start": index[start].date().isoformat(), "end": index[end].date().isoformat(),
                "rows": end - start + 1}

    return {
        "method": "custom_crisis_exposure",
        "ratios": None,
        "total_rows": total,
        "train": block(spec["train_start"], spec["train_end"]),
        "validation": block(spec["val_start"], spec["val_end"]),
        "test": block(spec["test_start"], spec["test_end"]),
    }


def variant_dir(name: str) -> Path:
    return WINDOWS_ROOT / name


def build_variant(features: pd.DataFrame, name: str, force: bool = False) -> tuple[Path, Path]:
    """Slice the extended matrix to a variant's span; write features + cutoffs.

    Resumable: if the existing cutoffs exactly match the expected definition and
    the feature matrix matches the expected span, nothing is rewritten unless
    ``force`` is set.
    """
    variant = variant_dir(name)
    variant.mkdir(parents=True, exist_ok=True)
    features_path = variant / "market_features.parquet"
    cutoffs_path = variant / "split_cutoffs.json"

    spec = VARIANT_SPLITS[name]
    span = slice(pd.Timestamp(spec["span_start"]), pd.Timestamp(spec["span_end"]))
    sliced = features.loc[span]
    if sliced.empty:
        raise ValueError(f"{name}: empty feature slice for {spec['span_start']}..{spec['span_end']}")
    expected = _expected_cutoffs(name, sliced.index)

    if not force and features_path.exists() and cutoffs_path.exists():
        existing = json.loads(cutoffs_path.read_text(encoding="utf-8"))
        if existing == expected:
            print(f"[prepare] {name}: up to date (features {sliced.index.min().date()} -> "
                  f"{sliced.index.max().date()}, {len(sliced)} rows)")
            return features_path, cutoffs_path
        print(f"[prepare] {name}: cutoffs differ from the experiment definition — rebuilding")

    sliced.to_parquet(features_path, engine="pyarrow")
    cutoffs_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    data_summary = {
        "variant": name,
        "label": spec["label"],
        "description": spec["description"],
        "span": {"start": sliced.index.min().date().isoformat(),
                 "end": sliced.index.max().date().isoformat(),
                 "rows": int(len(sliced))},
        "splits": expected,
        "tickers": list(TICKERS),
        "covid_test_window": {"start": COVID_TEST_START, "end": COVID_TEST_END},
        "leakage_guard": "no test-window row enters encoder training, scaling, "
                         "HMM fitting, PPO training, or checkpoint selection",
    }
    (variant / "data_summary.json").write_text(json.dumps(data_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare] {name}: wrote features ({len(sliced)} rows, "
          f"{sliced.index.min().date()} -> {sliced.index.max().date()}) and split cutoffs")
    return features_path, cutoffs_path


def prepare(force: bool) -> None:
    print("=" * 90)
    print("STAGE: PREPARE")
    print("=" * 90)
    features = build_extended_features()
    print(f"[prepare] Extended features: {features.index.min().date()} -> "
          f"{features.index.max().date()}, {len(features)} rows")
    for name in VARIANT_NAMES:
        build_variant(features, name, force=force)


# ---------------------------------------------------------------------------
# Stage 2: encoder
# ---------------------------------------------------------------------------


def run_encoder(name: str, device: str, config: EncoderConfig, force: bool) -> Path:
    variant = variant_dir(name)
    features_path = variant / "market_features.parquet"
    cutoffs_path = variant / "split_cutoffs.json"
    latent_path = variant / "latent_states.parquet"
    figures_dir = FIGURES_ROOT / name
    figures_dir.mkdir(parents=True, exist_ok=True)

    complete = (latent_path.exists() and (variant / "encoder.pt").exists()
                and (variant / "encoder_training_log.csv").exists())
    if complete and not force:
        print(f"[encoder] {name}: existing encoder/latents found — skipping (use --force to retrain)")
        return latent_path

    print(f"\n[encoder] {name}: training LSTM encoder on {device} ...", flush=True)
    t0 = time.time()
    result = build_artifacts(
        features_path=features_path,
        cutoffs_path=cutoffs_path,
        output_directory=variant,
        figures_directory=figures_dir,
        config=config,
        device_name=device,
    )
    t1 = time.time()
    print(f"[encoder] {name}: done in {t1 - t0:.1f}s; best epoch {result['best_epoch']}, "
          f"train loss {result['final_train_loss']:.6f}, val loss {result['final_validation_loss']:.6f}",
          flush=True)
    return latent_path


def encoder_command(args: argparse.Namespace) -> None:
    config = EncoderConfig(
        lookback_window=args.lookback_window,
        hidden_size=args.hidden_size,
        latent_dim=args.latent_dim,
        prediction_hidden_size=args.prediction_hidden_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    names = VARIANT_NAMES if args.variant == "all" else [args.variant]
    for name in names:
        run_encoder(name, args.device, config, force=args.force)


# ---------------------------------------------------------------------------
# Stage 3: multi-seed PPO
# ---------------------------------------------------------------------------


def run_multiseed_ppo(
    name: str,
    device: str,
    seeds: list[int] | None = None,
    resume: bool = False,
    total_timesteps: int | None = None,
    evaluation_frequency: int | None = None,
) -> dict:
    """Train PPO across seeds and evaluate each seed's best checkpoint on the test split.

    Resumable per seed: seeds already recorded in ``multiseed_results.json`` are
    skipped, so an interrupted run continues from the first missing seed.
    """
    if seeds is None:
        seeds = SEEDS
    variant = variant_dir(name)
    summary_path = variant / "multiseed_results.json"
    features_path = variant / "market_features.parquet"
    cutoffs_path = variant / "split_cutoffs.json"
    latent_path = variant / "latent_states.parquet"
    if not latent_path.exists():
        raise FileNotFoundError(
            f"{name}: no latent_states.parquet — run the 'encoder' stage first."
        )

    results = []
    completed_seeds = set()
    if resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        for r in prev.get("results", []):
            results.append(r)
            completed_seeds.add(int(r["seed"]))
        print(f"[ppo] {name}: resuming — {len(completed_seeds)} seeds already complete")

    for seed in seeds:
        if seed in completed_seeds:
            print(f"[ppo] {name}: skipping seed {seed} (already complete)")
            continue
        seed_dir = variant / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        figures_dir = FIGURES_ROOT / name / f"seed_{seed}"
        figures_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[ppo] {name} seed={seed}, lambda={LAMBDA}, device={device} ...", flush=True)
        t0 = time.time()
        config = PPOConfig(
            total_timesteps=total_timesteps or 20_000,
            evaluation_frequency=evaluation_frequency or 2_000,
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
            device=device,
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
        print(f"  seed {seed}: val_sharpe={seed_result['validation_sharpe']:.4f}, "
              f"test_sharpe={seed_result['test_sharpe']:.4f}, "
              f"cumret={seed_result['test_cumulative_return']:+.4%}, time={t1 - t0:.1f}s", flush=True)

        summary_path.write_text(
            json.dumps({"config": {"lambda": LAMBDA, "seeds": seeds}, "results": results}, indent=2) + "\n",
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
            print(f"  ensemble ({len(policies)} policies): Sharpe={ensemble_info['test_sharpe']:.4f}", flush=True)

    out = {"config": {"lambda": LAMBDA, "seeds": seeds}, "results": results}
    if ensemble_info:
        out["ensemble"] = ensemble_info
    summary_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    sharpes = [r["test_sharpe"] for r in results]
    print(f"[ppo] {name}: mean test Sharpe = {np.mean(sharpes):.4f} +/- "
          f"{np.std(sharpes, ddof=1) if len(sharpes) > 1 else float('nan'):.4f}", flush=True)
    return out


def ppo_command(args: argparse.Namespace) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    names = VARIANT_NAMES if args.variant == "all" else [args.variant]
    for name in names:
        run_multiseed_ppo(
            name,
            device=args.device,
            seeds=seeds,
            resume=args.resume,
            total_timesteps=args.total_timesteps,
            evaluation_frequency=args.evaluation_frequency,
        )


# ---------------------------------------------------------------------------
# Stage 4: COVID evaluation
# ---------------------------------------------------------------------------


def _load_variant_data(name: str):
    variant = variant_dir(name)
    features_path = variant / "market_features.parquet"
    cutoffs_path = variant / "split_cutoffs.json"
    latent_path = variant / "latent_states.parquet"
    if not latent_path.exists():
        raise FileNotFoundError(
            f"{name}: no latent_states.parquet — run the 'encoder' stage first "
            f"(e.g. `python src/run_crisis_exposure.py encoder --variant {name}`)."
        )
    data = load_environment_data(features_path, latent_path, cutoffs_path)
    features = pd.read_parquet(features_path)
    return variant, data, features, features_path, latent_path, cutoffs_path


def run_eval(name: str) -> dict:
    """Per-seed test metrics + ensemble + HMM/B&H baselines for one variant."""
    variant, data, features, features_path, latent_path, cutoffs_path = _load_variant_data(name)
    ms_path = variant / "multiseed_results.json"
    if not ms_path.exists():
        raise FileNotFoundError(f"{name}: no multiseed_results.json — run the 'ppo' stage first.")

    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    per_seed = []
    for r in ms["results"]:
        ckpt = Path(r["checkpoint_path"])
        if not ckpt.is_file():
            print(f"[eval] {name}: missing checkpoint for seed {r['seed']} — skipped")
            continue
        roll = run_rl_test(ckpt, data, cutoffs_path)
        m = compute_all_metrics(roll, f"RL seed={r['seed']}")
        eq = roll.target_weights[:, :-1].sum(axis=1)
        per_seed.append({
            "seed": int(r["seed"]),
            "selected_checkpoint_timestep": r.get("selected_checkpoint_timestep"),
            "validation_sharpe": r.get("validation_sharpe"),
            "test_sharpe": round(float(m["annualized_sharpe"]), 6),
            "test_sortino": round(float(m["annualized_sortino"]), 6) if m["annualized_sortino"] is not None else None,
            "test_cumulative_return": round(float(m["cumulative_return"]), 6),
            "test_max_drawdown": round(float(m["max_drawdown"]), 6),
            "test_mean_turnover": round(float(m["mean_daily_turnover"]), 6),
            "mean_equity_exposure": round(float(np.mean(eq)), 6),
            "checkpoint_path": str(ckpt),
        })

    ensemble_info = ms.get("ensemble")

    # Baselines on this variant's own train fit (HMM fitted on train rows only).
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    bh = run_buy_and_hold(data, cutoffs_path)
    baselines = {"buy_and_hold": compute_all_metrics(bh, "Buy & Hold")}
    for ns in (2, 3, 4):
        roll, _ = run_hmm_regime(data=data, features=features, cutoffs_path=cutoffs_path,
                                 n_states=ns, random_state=42)
        baselines[f"hmm_{ns}state"] = compute_all_metrics(roll, f"HMM {ns}-state")
    for ns in (2, 3, 4):
        hmm = fit_hmm(features=features, tickers=data.tickers, train_end=data.train_end,
                      n_states=ns, random_state=42)
        state_eq = np.empty(ns)
        for rank_i, state_i in enumerate(hmm.vol_rank):
            state_eq[state_i] = float(_EQUITY_FRACTIONS[ns][rank_i])
        env, start = make_test_environment(data, cutoffs_path)
        pol = HMMPolicy(hmm, features, data.tickers, test_start_pos)
        res = rollout(env, start, lambda obs, step, p=pol, w=state_eq: p.allocate_soft(obs, step, w))
        baselines[f"hmm_{ns}state_soft"] = compute_all_metrics(res, f"HMM {ns}-state soft")

    out = {
        "variant": name,
        "test_window": {"start": cutoffs["test"]["start"], "end": cutoffs["test"]["end"],
                        "rows": cutoffs["test"]["rows"]},
        "per_seed": per_seed,
        "ensemble": ensemble_info,
        "baselines": baselines,
    }
    (variant / "evaluation_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] {name}: {len(per_seed)} seeds evaluated; "
          f"B&H Sharpe={baselines['buy_and_hold']['annualized_sharpe']:.3f}, "
          f"HMM2 Sharpe={baselines['hmm_2state']['annualized_sharpe']:.3f}")
    return out


def eval_command(args: argparse.Namespace) -> None:
    names = VARIANT_NAMES if args.variant == "all" else [args.variant]
    for name in names:
        run_eval(name)


# ---------------------------------------------------------------------------
# Stage 5: latent Mahalanobis diagnostics
# ---------------------------------------------------------------------------


def mahalanobis_distance(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    inv_cov = np.linalg.pinv(cov)
    diff = x - mean
    return float(np.sqrt(diff @ inv_cov @ diff))


def mahalanobis_matrix(points: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.pinv(cov)
    d = points - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


def knn_ood_score(test_points: np.ndarray, train_points: np.ndarray, k: int) -> np.ndarray:
    ref = train_points
    if len(ref) > 3000:
        rng = np.random.default_rng(0)
        ref = ref[rng.choice(len(ref), 3000, replace=False)]
    scores = np.empty(len(test_points))
    for i, p in enumerate(test_points):
        dists = np.linalg.norm(ref - p, axis=1)
        scores[i] = np.sort(dists)[:k].mean()
    return scores


def run_latent(name: str) -> dict:
    """Train->Val/Test latent shift (Mahalanobis + kNN) with train-only reference."""
    variant, data, features, *_ = _load_variant_data(name)
    cutoffs_path = variant / "split_cutoffs.json"
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    latents = data.latent_states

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
        return {
            "mean_mahalanobis": round(float(mah.mean()), 4),
            "median_mahalanobis": round(float(np.median(mah)), 4),
            "p90_mahalanobis": round(float(np.quantile(mah, 0.90)), 4),
            "mean_knn_ood": round(float(knn.mean()), 4),
        }

    out = {
        "variant": name,
        "reference_split": "train",
        "train": shift(train),
        "validation": shift(val),
        "test": shift(test),
    }
    (variant / "latent_shift.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[latent] {name}: train->test mean Mahalanobis = {out['test']['mean_mahalanobis']}, "
          f"mean kNN OOD = {out['test']['mean_knn_ood']}")
    return out


def latent_command(args: argparse.Namespace) -> None:
    names = VARIANT_NAMES if args.variant == "all" else [args.variant]
    for name in names:
        run_latent(name)


# ---------------------------------------------------------------------------
# Stage 6: volatility-vs-equity-exposure analysis
# ---------------------------------------------------------------------------


def run_exposure(name: str) -> dict:
    """Bucket COVID test days by realized-vol and latent-shift; report policy exposure."""
    variant, data, features, *_ = _load_variant_data(name)
    cutoffs_path = variant / "split_cutoffs.json"
    ms_path = variant / "multiseed_results.json"
    if not ms_path.exists():
        raise FileNotFoundError(f"{name}: no multiseed_results.json — run the 'ppo' stage first.")
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    ms = json.loads(ms_path.read_text(encoding="utf-8"))

    test_lo = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
    test_hi = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["end"]))) + 1
    vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
    test_vol = features[vol_cols].mean(axis=1).to_numpy()[test_lo:test_hi]

    train = data.latent_states[: data.train_end]
    test_mah = mahalanobis_matrix(data.latent_states[test_lo:test_hi],
                                  train.mean(axis=0), np.cov(train, rowvar=False))

    eq_all, ret_all = [], []
    for r in ms["results"]:
        ckpt = Path(r["checkpoint_path"])
        if not ckpt.is_file():
            continue
        roll = run_rl_test(ckpt, data, cutoffs_path)
        eq_all.append(roll.target_weights[:, :-1].sum(axis=1))
        ret_all.append(roll.net_returns)
    eq = np.mean(np.vstack(eq_all), axis=0) if eq_all else np.zeros(len(test_vol))
    ret = np.mean(np.vstack(ret_all), axis=0) if ret_all else np.zeros(len(test_vol))

    def tercile_masks(x: np.ndarray) -> list[np.ndarray]:
        q = np.quantile(x, [1 / 3, 2 / 3])
        return [x <= q[0], (x > q[0]) & (x <= q[1]), x > q[1]]

    out = {"variant": name, "test_window_days": int(len(test_vol)),
           "n_seeds": len(eq_all), "vol_buckets": {}, "latent_shift_buckets": {},
           "quintiles": {"vol": [], "equity_exposure": []}}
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
    qs = np.quantile(test_vol, np.linspace(0, 1, 6))
    for i in range(5):
        m = (test_vol > qs[i]) & (test_vol <= qs[i + 1])
        if i == 0:
            m = test_vol <= qs[1]
        if m.sum() > 0:
            out["quintiles"]["vol"].append(round(float(test_vol[m].mean()), 6))
            out["quintiles"]["equity_exposure"].append(round(float(eq[m].mean()), 6))

    (variant / "exposure_analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[exposure] {name}: low-vol equity={out['vol_buckets']['low']['mean_equity_exposure']:.3f}, "
          f"high-vol equity={out['vol_buckets']['high']['mean_equity_exposure']:.3f}")
    return out


def exposure_command(args: argparse.Namespace) -> None:
    names = VARIANT_NAMES if args.variant == "all" else [args.variant]
    for name in names:
        run_exposure(name)


# ---------------------------------------------------------------------------
# Stage 7: cross-variant statistics + figures
# ---------------------------------------------------------------------------


def aggregate_from_rows(rows: list[dict]) -> dict:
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
        "mean_mean_equity_exposure": round(float(np.mean([r["mean_equity_exposure"] for r in rows])), 6),
    }


def paired_test(a: list[float], b: list[float], c: list[float]) -> dict:
    from scipy import stats
    a, b, c = map(np.asarray, (a, b, c))
    return {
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


def seed_bootstrap_ci(values: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return {"n_seeds": int(len(values)), "mean": round(float(values.mean()), 6),
            "ci_2.5": round(float(np.percentile(draws, 2.5)), 6),
            "ci_97.5": round(float(np.percentile(draws, 97.5)), 6)}


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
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


def run_report() -> dict:
    """Combine per-variant results into a cross-variant summary (no conclusions)."""
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = {name: VARIANT_SPLITS[name]["label"] for name in VARIANT_NAMES}
    summary = {
        "design": {
            "name": "crisis-exposure A/B/C encoder experiment",
            "test_window": {"start": COVID_TEST_START, "end": COVID_TEST_END},
            "seeds": SEEDS,
            "lambda": LAMBDA,
            "encoder_config": {"window": {name: {"span": [VARIANT_SPLITS[name]["span_start"],
                                                        VARIANT_SPLITS[name]["span_end"]],
                                                 "train": [VARIANT_SPLITS[name]["train_start"],
                                                           VARIANT_SPLITS[name]["train_end"]]} for name in VARIANT_NAMES}},
            "leakage_guard": "COVID test window (2021-10-29 -> 2022-06-29) excluded from "
                             "encoder training/scaling, HMM fitting, PPO training, "
                             "checkpoint selection, and hyperparameter selection",
        },
        "variants": {},
        "stats": {},
        "bootstrap": {},
    }
    for name in VARIANT_NAMES:
        ev_path = variant_dir(name) / "evaluation_results.json"
        if not ev_path.exists():
            raise FileNotFoundError(
                f"{name}: no evaluation_results.json — run the 'eval' stage first."
            )
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        lat_path = variant_dir(name) / "latent_shift.json"
        if not lat_path.exists():
            raise FileNotFoundError(
                f"{name}: no latent_shift.json — run the 'latent' stage first."
            )
        lat = json.loads(lat_path.read_text(encoding="utf-8"))
        exp = json.loads((variant_dir(name) / "exposure_analysis.json").read_text(encoding="utf-8"))
        rows = [r for r in ev["per_seed"] if r.get("test_sharpe") is not None]
        summary["variants"][name] = {
            "label": labels[name],
            "aggregate": aggregate_from_rows(rows),
            "per_seed": rows,
            "ensemble": ev["ensemble"],
            "baselines": ev["baselines"],
            "latent_shift": lat,
            "exposure": exp,
        }
        print(f"[report] {name} ({labels[name]}): test Sharpe "
              f"{summary['variants'][name]['aggregate']['mean_test_sharpe']:.4f} "
              f"+/- {summary['variants'][name]['aggregate']['std_test_sharpe']:.4f}")

    A, B, C = (summary["variants"][n]["aggregate"]["mean_test_sharpe"] for n in VARIANT_NAMES)
    summary["stats"] = {
        "sharpe": paired_test(
            [r["test_sharpe"] for r in summary["variants"]["short_history"]["per_seed"]],
            [r["test_sharpe"] for r in summary["variants"]["long_normal"]["per_seed"]],
            [r["test_sharpe"] for r in summary["variants"]["long_crisis"]["per_seed"]],
        ),
        "cumulative_return": paired_test(
            [r["test_cumulative_return"] for r in summary["variants"]["short_history"]["per_seed"]],
            [r["test_cumulative_return"] for r in summary["variants"]["long_normal"]["per_seed"]],
            [r["test_cumulative_return"] for r in summary["variants"]["long_crisis"]["per_seed"]],
        ),
    }
    for field in ("sharpe", "cumulative_return"):
        st = summary["stats"][field]
        print(f"[report] {field}: A={st['mean_a']:.4f} B={st['mean_b']:.4f} C={st['mean_c']:.4f} | "
              f"p(A,B)={st['p_a_vs_b']:.4f} p(A,C)={st['p_a_vs_c']:.4f} p(B,C)={st['p_b_vs_c']:.4f}")

    sharpes = {name: [r["test_sharpe"] for r in summary["variants"][name]["per_seed"]]
               for name in VARIANT_NAMES}
    cumrets = {name: [r["test_cumulative_return"] for r in summary["variants"][name]["per_seed"]]
               for name in VARIANT_NAMES}
    summary["bootstrap"] = {
        "seed_sharpe_ci": {name: seed_bootstrap_ci(sharpes[name]) for name in VARIANT_NAMES},
        "paired_seed_sharpe_diff": {
            "C_minus_A": paired_bootstrap_diff(sharpes["short_history"], sharpes["long_crisis"]),
            "B_minus_A": paired_bootstrap_diff(sharpes["short_history"], sharpes["long_normal"]),
            "C_minus_B": paired_bootstrap_diff(sharpes["long_normal"], sharpes["long_crisis"]),
        },
    }
    # Moving-block bootstrap on the ensemble daily returns (COVID test).
    for name in VARIANT_NAMES:
        ens = summary["variants"][name].get("ensemble")
        if not ens:
            continue
        variant, data, features, *_ = _load_variant_data(name)
        cutoffs_path = variant_dir(name) / "split_cutoffs.json"
        ms = json.loads((variant_dir(name) / "multiseed_results.json").read_text(encoding="utf-8"))
        ckpts = [Path(r["checkpoint_path"]) for r in ms["results"] if Path(r["checkpoint_path"]).is_file()]
        if len(ckpts) < 2:
            continue
        from stable_baselines3 import PPO as PPOModel
        policies = [PPOModel.load(str(cp), device="cpu") for cp in ckpts]
        ensemble_pol = EnsemblePolicy(policies)
        env, start = make_test_environment(data, cutoffs_path)

        def ens_action(obs, step):
            action, _ = ensemble_pol.predict(obs, deterministic=True)
            return np.asarray(action, dtype=np.float64)

        res = rollout(env, start, ens_action)
        dist = moving_block_bootstrap_sharpe(res.net_returns, n_boot=2000, block_size=5, seed=0)
        summary["bootstrap"][f"ensemble_{name}_moving_block_sharpe"] = {
            "mean": round(float(np.sqrt(252) * res.net_returns.mean() / res.net_returns.std(ddof=1)), 6),
            "ci_2.5": round(float(np.percentile(dist, 2.5)), 6),
            "ci_97.5": round(float(np.percentile(dist, 97.5)), 6),
        }

    out_path = EXPERIMENT_ROOT / "run_abc_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[report] saved -> {out_path}")
    return summary


def make_figures(summary: dict) -> None:
    """Render the cross-variant figures (prefixed run_abc_* to avoid clobbering)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    # FIG 1: training windows with the 2008 crisis shaded.
    fig, ax = plt.subplots(figsize=(10, 3.6))
    y_ticks, y_labels = [], []
    for i, name in enumerate(VARIANT_NAMES):
        spec = VARIANT_SPLITS[name]
        t0, t1 = pd.Timestamp(spec["train_start"]), pd.Timestamp(spec["train_end"])
        ax.barh(i, width=(t1 - t0).days, left=t0.toordinal(),
                color=VARIANT_COLORS[spec["label"]], alpha=0.8, height=0.55)
        y_ticks.append(i)
        y_labels.append(f"{spec['label']} {name} (train {t0.date()} -> {t1.date()})")
    ax.axvspan(pd.Timestamp("2007-12-01").toordinal(), pd.Timestamp("2009-03-09").toordinal(),
               color="red", alpha=0.15, label="2008 GFC")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlim(pd.Timestamp("2005-01-01").toordinal(), pd.Timestamp("2022-12-31").toordinal())
    ax.set_xticks([pd.Timestamp(y, 1, 1).toordinal() for y in range(2005, 2023, 2)])
    ax.set_xticklabels([str(y) for y in range(2005, 2023, 2)])
    ax.set_xlabel("Year")
    ax.set_title(f"Encoder training windows (COVID test {COVID_TEST_START} -> {COVID_TEST_END} untouched)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = FIGURES_ROOT / "run_abc_training_windows.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # FIG 2: latent PCA (train/val/test) per variant.
    from sklearn.decomposition import PCA
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    for ax, name in zip(axes, VARIANT_NAMES):
        variant, data, features, *_ = _load_variant_data(name)
        cutoffs = json.loads((variant_dir(name) / "split_cutoffs.json").read_text(encoding="utf-8"))
        pos = {}
        for s in ("train", "validation", "test"):
            pos[s] = (int(data.dates.get_loc(pd.Timestamp(cutoffs[s]["start"]))),
                      int(data.dates.get_loc(pd.Timestamp(cutoffs[s]["end"]))) + 1)
        pca = PCA(n_components=2).fit(data.latent_states)
        proj = pca.transform(data.latent_states)
        ax.scatter(proj[pos["train"][0]:pos["train"][1], 0], proj[pos["train"][0]:pos["train"][1], 1],
                   s=6, c="tab:gray", alpha=0.4, label="train")
        ax.scatter(proj[pos["validation"][0]:pos["validation"][1], 0], proj[pos["validation"][0]:pos["validation"][1], 1],
                   s=6, c="gold", alpha=0.6, label="validation")
        ax.scatter(proj[pos["test"][0]:pos["test"][1], 0], proj[pos["test"][0]:pos["test"][1], 1],
                   s=10, c="tab:red", label="COVID test")
        ax.set_title(f"{VARIANT_SPLITS[name]['label']} ({name})", color=VARIANT_COLORS[VARIANT_SPLITS[name]["label"]])
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Latent representation PCA (COVID test highlighted)")
    fig.tight_layout()
    out = FIGURES_ROOT / "run_abc_latent_pca.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # FIG 3: realized volatility vs mean equity exposure on the COVID test.
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in VARIANT_NAMES:
        exp = summary["variants"][name]["exposure"]
        label = VARIANT_SPLITS[name]["label"]
        ax.plot(exp["quintiles"]["vol"], exp["quintiles"]["equity_exposure"],
                marker="o", linestyle=VARIANT_LINESTYLES[label], color=VARIANT_COLORS[label],
                label=f"{label} ({name})")
    ax.axhline(1.0, color="black", ls=":", lw=1.0, label="Buy & Hold (100% equity)")
    ax.set_xlabel("Mean realized volatility (20d, test-day quintile)")
    ax.set_ylabel("Mean PPO equity exposure (8 seeds)")
    ax.set_title("Policy equity exposure vs market volatility during COVID test")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES_ROOT / "run_abc_vol_vs_exposure.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # FIG 4: per-seed COVID test Sharpe distribution.
    fig, ax = plt.subplots(figsize=(7.5, 5))
    data_box, labels = [], []
    for i, name in enumerate(VARIANT_NAMES):
        label = VARIANT_SPLITS[name]["label"]
        sharpes = [r["test_sharpe"] for r in summary["variants"][name]["per_seed"]]
        data_box.append(sharpes)
        labels.append(f"{label}\n({name})")
        rng = np.random.default_rng(1234 + i)
        ax.scatter(np.random.normal(i, 0.06, size=len(sharpes)), sharpes,
                   color=VARIANT_COLORS[label], zorder=3, s=35)
    ax.boxplot(data_box, labels=labels, widths=0.45, patch_artist=True, boxprops=dict(alpha=0.6))
    for patch, name in zip(ax.patches, VARIANT_NAMES):
        patch.set_facecolor(VARIANT_COLORS[VARIANT_SPLITS[name]["label"]])
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    ax.set_ylabel("COVID test Sharpe ratio")
    ax.set_title("Per-seed COVID test Sharpe by variant (8 seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIGURES_ROOT / "run_abc_seed_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")

    # FIG 5: COVID equity curves (per-seed medians) per variant.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name in VARIANT_NAMES:
        variant, data, features, *_ = _load_variant_data(name)
        cutoffs_path = variant_dir(name) / "split_cutoffs.json"
        ms = json.loads((variant_dir(name) / "multiseed_results.json").read_text(encoding="utf-8"))
        curves = []
        for r in ms["results"]:
            ckpt = Path(r["checkpoint_path"])
            if ckpt.is_file():
                roll = run_rl_test(ckpt, data, cutoffs_path)
                curves.append(np.cumprod(1.0 + roll.net_returns))
        if curves:
            med = np.median(np.vstack(curves), axis=0)
            label = VARIANT_SPLITS[name]["label"]
            ax.plot(np.arange(len(med)), med, VARIANT_LINESTYLES[label], color=VARIANT_COLORS[label],
                    label=f"{label} median of {len(curves)} seeds")
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_title("COVID test-window equity curves (A/B/C per-seed median)")
    ax.set_xlabel("Trading day in test window")
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES_ROOT / "run_abc_equity_covid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out}")


def report_command(args: argparse.Namespace) -> None:
    summary = run_report()
    if not args.no_figures:
        make_figures(summary)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def resolve_device(requested: str | None) -> str:
    if requested is not None:
        return requested
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crisis-exposure A/B/C encoder experiment runner (Colab-GPU ready).",
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    def add_variant(p):
        p.add_argument("--variant", default="all",
                       choices=["all", *VARIANT_NAMES],
                       help="Which encoder variant to process (default: all).")

    def add_device(p):
        p.add_argument("--device", default=None, choices=["cpu", "cuda"],
                       help="PyTorch device (default: cuda if available else cpu).")

    p_prep = sub.add_parser("prepare", help="Build extended features + per-variant splits.")
    p_prep.add_argument("--force", action="store_true", help="Rebuild even if up to date.")
    p_prep.set_defaults(func=prepare_command)

    p_enc = sub.add_parser("encoder", help="Train the LSTM encoder for one/all variants.")
    add_variant(p_enc)
    add_device(p_enc)
    p_enc.add_argument("--epochs", type=int, default=EncoderConfig.epochs)
    p_enc.add_argument("--lookback-window", type=int, default=EncoderConfig.lookback_window)
    p_enc.add_argument("--hidden-size", type=int, default=EncoderConfig.hidden_size)
    p_enc.add_argument("--latent-dim", type=int, default=EncoderConfig.latent_dim)
    p_enc.add_argument("--prediction-hidden-size", type=int, default=EncoderConfig.prediction_hidden_size)
    p_enc.add_argument("--batch-size", type=int, default=EncoderConfig.batch_size)
    p_enc.add_argument("--learning-rate", type=float, default=EncoderConfig.learning_rate)
    p_enc.add_argument("--seed", type=int, default=EncoderConfig.seed)
    p_enc.add_argument("--force", action="store_true", help="Retrain even if latents exist.")
    p_enc.set_defaults(func=encoder_command)

    p_ppo = sub.add_parser("ppo", help="Run 8-seed PPO training for one/all variants.")
    add_variant(p_ppo)
    add_device(p_ppo)
    p_ppo.add_argument("--seeds", default=None,
                       help="Comma-separated seeds to run (default: all 8 experiment seeds).")
    p_ppo.add_argument("--resume", action="store_true",
                       help="Skip seeds already recorded in multiseed_results.json.")
    p_ppo.add_argument("--total-timesteps", type=int, default=None)
    p_ppo.add_argument("--evaluation-frequency", type=int, default=None)
    p_ppo.set_defaults(func=ppo_command)

    p_eval = sub.add_parser("eval", help="COVID test-window evaluation (per-seed + baselines).")
    add_variant(p_eval)
    p_eval.set_defaults(func=eval_command)

    p_lat = sub.add_parser("latent", help="Latent Mahalanobis/kNN shift diagnostics.")
    add_variant(p_lat)
    p_lat.set_defaults(func=latent_command)

    p_exp = sub.add_parser("exposure", help="Volatility-vs-equity-exposure analysis.")
    add_variant(p_exp)
    p_exp.set_defaults(func=exposure_command)

    p_rep = sub.add_parser("report", help="Cross-variant statistics + figures.")
    p_rep.add_argument("--no-figures", action="store_true")
    p_rep.set_defaults(func=report_command)

    return parser


def prepare_command(args: argparse.Namespace) -> None:
    prepare(force=args.force)


def main() -> None:
    args = build_parser().parse_args()
    if hasattr(args, "device"):
        args.device = resolve_device(args.device)
    args.func(args)


if __name__ == "__main__":
    main()