"""Phase 3 research: latent distribution shift across the three windows.

Analyzes the 24-dimensional frozen LSTM latent states for each window
(original, COVID, rate-hike), comparing the train / validation / test latent
distributions with quantitative shift metrics:

  * per-split latent mean and covariance (diagonal)
  * Mahalanobis distance of each test/validation latent from the *train*
    distribution (train mean + train covariance estimated on train only)
  * nearest-neighbour OOD score: mean distance from each point to its k
    nearest neighbours in the train set (train-only reference)
  * PCA projection colored by split
  * latent realised-volatility distributions per split

All reference statistics (train mean/cov, kNN set) are estimated from the
training split only to avoid leakage.  Produces a compact comparison:
    Window | Train->Test shift | Validation->Test shift | RL test Sharpe

Reproducible from:
    python src/latent_shift.py
"""

from __future__ import annotations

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

from env import load_environment_data
from encoder import pca_2d

PROJECT_ROOT = Path(__file__).parent.parent

WINDOW_PATHS = {
    "original": {
        "features": PROJECT_ROOT / "data/processed/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/split_cutoffs.json",
        "rl_test_sharpe": 1.7794,
    },
    "covid": {
        "features": PROJECT_ROOT / "data/processed/windows/covid/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/covid/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/covid/split_cutoffs.json",
        "rl_test_sharpe": -0.6467,
    },
    "rate_hike": {
        "features": PROJECT_ROOT / "data/processed/windows/rate_hike/market_features.parquet",
        "latents": PROJECT_ROOT / "data/processed/windows/rate_hike/latent_states.parquet",
        "cutoffs": PROJECT_ROOT / "data/processed/windows/rate_hike/split_cutoffs.json",
        "rl_test_sharpe": 0.6641,
    },
}

K_NEIGHBOURS = 5


def mahalanobis_distance(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    """Mahalanobis distance of a single point from a reference distribution."""
    inv_cov = np.linalg.pinv(cov)
    diff = x - mean
    return float(np.sqrt(diff @ inv_cov @ diff))


def knn_ood_score(test_points: np.ndarray, train_points: np.ndarray, k: int) -> np.ndarray:
    """Mean distance to the k nearest neighbours in the train set (per point).

    The train set is the reference "in-distribution" manifold; points far from
    all training latents get high scores.  Uses Euclidean distance (Mahalanobis
    already handles correlation via the train covariance).
    """
    # Subsample train if very large to keep this tractable.
    ref = train_points
    if len(ref) > 3000:
        rng = np.random.default_rng(0)
        ref = ref[rng.choice(len(ref), 3000, replace=False)]
    scores = np.empty(len(test_points))
    for i, p in enumerate(test_points):
        dists = np.linalg.norm(ref - p, axis=1)
        scores[i] = np.sort(dists)[:k].mean()
    return scores


def split_slices(index: pd.DatetimeIndex, cutoffs_path: Path) -> dict[str, tuple[int, int]]:
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    slices = {}
    for name in ("train", "validation", "test"):
        start = pd.Timestamp(cutoffs[name]["start"])
        end = pd.Timestamp(cutoffs[name]["end"])
        slices[name] = (int(index.get_loc(start)), int(index.get_loc(end)) + 1)
    return slices


def analyze_window(window_name: str) -> dict[str, Any]:
    paths = WINDOW_PATHS[window_name]
    data = load_environment_data(paths["features"], paths["latents"], paths["cutoffs"])
    latents = data.latent_states
    slices = split_slices(data.dates, paths["cutoffs"])
    features = pd.read_parquet(paths["features"])
    vol_cols = [c for c in features.columns if c.endswith("__realized_volatility_20d")]
    realized_vol = features[vol_cols].mean(axis=1).to_numpy()

    train_slice = slices["train"]
    val_slice = slices["validation"]
    test_slice = slices["test"]

    train = latents[train_slice[0]:train_slice[1]]
    val = latents[val_slice[0]:val_slice[1]]
    test = latents[test_slice[0]:test_slice[1]]

    # Train-only reference statistics
    train_mean = train.mean(axis=0)
    train_cov = np.cov(train, rowvar=False)

    # Shift metrics
    def split_shift(split_points: np.ndarray, name: str) -> dict[str, float]:
        mah_d = np.array([mahalanobis_distance(p, train_mean, train_cov) for p in split_points])
        knn = knn_ood_score(split_points, train, K_NEIGHBOURS)
        return {
            f"{name}_mean_mahalanobis": round(float(mah_d.mean()), 4),
            f"{name}_median_mahalanobis": round(float(np.median(mah_d)), 4),
            f"{name}_p90_mahalanobis": round(float(np.quantile(mah_d, 0.90)), 4),
            f"{name}_mean_knn_ood": round(float(knn.mean()), 4),
            f"{name}_median_knn_ood": round(float(np.median(knn)), 4),
        }

    train_shift = split_shift(train, "train")  # should be near baseline
    val_shift = split_shift(val, "val")
    test_shift = split_shift(test, "test")

    # Distribution statistics
    def split_stats(split_points: np.ndarray, name: str) -> dict[str, Any]:
        vol_of_latents = latents[
            slice(slices[name][0], slices[name][1])
        ]
        return {
            f"{name}_mean": [round(float(x), 6) for x in split_points.mean(axis=0)],
            f"{name}_diag_cov": [round(float(x), 6) for x in np.diag(np.cov(split_points, rowvar=False))],
            f"{name}_mean_norm": round(float(np.linalg.norm(split_points.mean(axis=0))), 4),
            f"{name}_mean_vol_of_latents": round(float(realized_vol[slices[name][0]:slices[name][1]].mean()), 6),
        }

    stats = {}
    for name, sl in (("train", train), ("validation", val), ("test", test)):
        stats.update(split_stats(sl, name))

    # Combined PCA figure
    combined = np.vstack([train, val, test])
    proj = pca_2d(combined)
    labels = (["train"] * len(train)) + (["val"] * len(val)) + (["test"] * len(test))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {"train": "tab:blue", "val": "tab:green", "test": "tab:red"}
    for label in ("train", "val", "test"):
        mask = np.array(labels) == label
        axes[0].scatter(proj[mask, 0], proj[mask, 1], s=12, alpha=0.7, c=colors[label], label=label)
    axes[0].set_title(f"{window_name} — latent PCA colored by split")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Mahalanobis CDF comparison
    for name, split_points in (("train", train), ("val", val), ("test", test)):
        mah_d = np.array([mahalanobis_distance(p, train_mean, train_cov) for p in split_points])
        axes[1].hist(mah_d, bins=60, alpha=0.5, density=True, label=name)
    axes[1].set_title(f"{window_name} — Mahalanobis dist from train distribution")
    axes[1].set_xlabel("Mahalanobis distance")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig_path = PROJECT_ROOT / f"reports/figures/latent_shift_{window_name}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {fig_path}")

    return {
        "window": window_name,
        "rl_test_sharpe": paths["rl_test_sharpe"],
        "shifts": {
            "train": train_shift,
            "validation": val_shift,
            "test": test_shift,
        },
        "distribution_stats": stats,
    }


def main() -> None:
    results = {}
    summary_rows = []
    for window in WINDOW_PATHS:
        print(f"\n=== {window} ===", flush=True)
        results[window] = analyze_window(window)

    out_path = PROJECT_ROOT / "data/processed/latent_shift_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    # Compact comparison table
    print("\n" + "=" * 110)
    print("COMPACT LATENT-SHIFT SUMMARY")
    print("=" * 110)
    header = (f"{'Window':<12} {'Train->Test Mah':>16} {'Val->Test Mah':>14} "
              f"{'Train->Test kNN':>15} {'Val->Test kNN':>13} {'RL test Sharpe':>15}")
    print(header)
    print("-" * len(header))
    for w, r in results.items():
        train_test = r["shifts"]["test"]["test_mean_mahalanobis"]
        val_test = r["shifts"]["test"]["test_mean_mahalanobis"] - r["shifts"]["validation"]["val_mean_mahalanobis"]
        train_knn = r["shifts"]["test"]["test_mean_knn_ood"]
        val_knn = r["shifts"]["test"]["test_mean_knn_ood"] - r["shifts"]["validation"]["val_mean_knn_ood"]
        print(f"{w:<12} {train_test:>16.4f} {val_test:>14.4f} {train_knn:>15.4f} {val_knn:>13.4f} "
              f"{r['rl_test_sharpe']:>+15.4f}")


if __name__ == "__main__":
    main()