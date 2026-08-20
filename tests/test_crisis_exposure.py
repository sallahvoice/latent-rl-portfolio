"""Tests for the crisis-exposure A/B/C experiment: chronology, leakage, and config.

These tests verify the exact experiment design in ``src/run_crisis_exposure.py``:

1. Data availability — the earliest post-warmup feature date is 2005-02-01 and
   all 8 assets are aligned over the full extended range.
2. Chronology / data leakage — the COVID test window (2021-10-29 -> 2022-06-29)
   is the identical final suffix of every variant, no test-row ever enters any
   training / selection split, and no post-test data exists.
3. Configuration correctness — the fixed 8 seeds, lambda=0.05, and the exact
   encoder / PPO hyperparameters are preserved.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_crisis_exposure as rce  # noqa: E402
from encoder import EncoderConfig, prediction_anchors  # noqa: E402
from rl_agent import PPOConfig  # noqa: E402

COVID_TEST_START = rce.COVID_TEST_START
COVID_TEST_END = rce.COVID_TEST_END


def _feature_index() -> pd.DatetimeIndex:
    """Build the real extended feature matrix index (no files written)."""
    return rce.build_extended_features().index


class DataAvailabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.features = rce.build_extended_features()

    def test_all_eight_assets_present_with_full_alignment(self):
        tickers = sorted({col.split("__", maxsplit=1)[0] for col in self.features.columns})
        self.assertEqual(tickers, sorted(rce.TICKERS))
        self.assertEqual(self.features.shape[1], 8 * 4)  # 4 features per ticker

    def test_earliest_feature_date_is_2005_02_01(self):
        # Raw data starts 2005-01-03; the 20-day rolling features make the first
        # complete feature row 2005-02-01.  The long_crisis variant must start here.
        self.assertEqual(self.features.index.min().date().isoformat(), "2005-02-01")

    def test_extended_range_ends_at_2025_06_27(self):
        self.assertEqual(self.features.index.max().date().isoformat(), "2025-06-27")

    def test_no_missing_rows_in_any_variant_span(self):
        for name in rce.VARIANT_NAMES:
            spec = rce.VARIANT_SPLITS[name]
            span = self.features.loc[
                pd.Timestamp(spec["span_start"]):pd.Timestamp(spec["span_end"])
            ]
            self.assertFalse(span.isna().any().any(), f"{name} span contains NaN")
            self.assertTrue(span.index.is_monotonic_increasing)


class ChronologyAndLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = _feature_index()

    def _positions(self, name: str) -> dict[str, tuple[int, int]]:
        spec = rce.VARIANT_SPLITS[name]
        index = _in_span(self.index, spec["span_start"], spec["span_end"])
        positions = {}
        for key, s, e in (("train", spec["train_start"], spec["train_end"]),
                          ("validation", spec["val_start"], spec["val_end"]),
                          ("test", spec["test_start"], spec["test_end"])):
            positions[key] = (int(index.get_loc(pd.Timestamp(s))),
                              int(index.get_loc(pd.Timestamp(e))) + 1)
        return positions


def _in_span(index: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    """Return the index rows in [start, end] (pandas 3.0 safe)."""
    mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
    return index[mask]

    def test_test_window_is_the_fixed_covid_window_for_every_variant(self):
        for name in rce.VARIANT_NAMES:
            spec = rce.VARIANT_SPLITS[name]
            self.assertEqual(spec["test_start"], COVID_TEST_START, name)
            self.assertEqual(spec["test_end"], COVID_TEST_END, name)

    def test_every_variant_uses_identical_val_and_train_end(self):
        for name in rce.VARIANT_NAMES:
            spec = rce.VARIANT_SPLITS[name]
            self.assertEqual(spec["train_end"], rce.TRAIN_END, name)
            self.assertEqual(spec["val_start"], rce.VAL_START, name)
            self.assertEqual(spec["val_end"], rce.VAL_END, name)

    def test_splits_are_gapless_and_chronological(self):
        for name in rce.VARIANT_NAMES:
            p = self._positions(name)
            self.assertEqual(p["train"][0], 0, f"{name}: train must start at position 0")
            self.assertEqual(p["train"][1], p["validation"][0], f"{name}: train/val not adjacent")
            self.assertEqual(p["validation"][1], p["test"][0], f"{name}: val/test not adjacent")
            self.assertEqual(p["test"][1], len(self.index), f"{name}: test must be the final suffix")

    def test_test_dates_strictly_follow_train_and_validation(self):
        for name in rce.VARIANT_NAMES:
            spec = rce.VARIANT_SPLITS[name]
            train_end = pd.Timestamp(spec["train_end"])
            val_start = pd.Timestamp(spec["val_start"])
            val_end = pd.Timestamp(spec["val_end"])
            test_start = pd.Timestamp(spec["test_start"])
            self.assertLess(train_end, val_start, name)
            self.assertLess(val_end, test_start, name)
            self.assertGreaterEqual(test_start, pd.Timestamp(COVID_TEST_START), name)

    def test_no_test_window_label_enters_encoder_training_or_scaling(self):
        # The encoder scaler is fit on the train split only and the prediction
        # anchors are pre-test.  Every train/validation anchor predicts a label
        # strictly before the COVID test window.
        for name in rce.VARIANT_NAMES:
            p = self._positions(name)
            anchors = prediction_anchors(p)
            test_start_pos = p["test"][0]
            for split in ("train", "validation"):
                # Anchor t predicts the label at t+1, so its label row is t+1.
                label_rows = anchors[split] + 1
                self.assertLess(
                    int(label_rows.max()), test_start_pos,
                    f"{name}: {split} anchors leak a test-window label",
                )

    def test_train_rows_are_a_strict_prefix_with_no_post_test_data(self):
        for name in rce.VARIANT_NAMES:
            spec = rce.VARIANT_SPLITS[name]
            index = _in_span(self.index, spec["span_start"], spec["span_end"])
            train_rows = int(index.get_loc(pd.Timestamp(spec["train_end"]))) + 1
            self.assertEqual(train_rows + 167 + 167, len(index),
                             f"{name}: row counts do not match train/167/167 partitioning")

    def test_variant_row_counts_match_expected_history(self):
        expected_rows = {"short_history": 1111, "long_normal": 3351, "long_crisis": 4383}
        for name, n_rows in expected_rows.items():
            spec = rce.VARIANT_SPLITS[name]
            span = _in_span(self.index, spec["span_start"], spec["span_end"])
            self.assertEqual(len(span), n_rows, name)


class BuildVariantTests(unittest.TestCase):
    def test_build_variant_writes_exact_cutoffs_and_is_resumable(self):
        features = rce.build_extended_features()
        with tempfile.TemporaryDirectory() as tmp:
            rce.WINDOWS_ROOT = Path(tmp)
            try:
                for name in rce.VARIANT_NAMES:
                    features_path, cutoffs_path = rce.build_variant(features, name)
                    import json
                    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
                    spec = rce.VARIANT_SPLITS[name]
                    self.assertEqual(cutoffs["train"]["start"], spec["train_start"])
                    self.assertEqual(cutoffs["test"]["start"], COVID_TEST_START)
                    self.assertEqual(cutoffs["test"]["end"], COVID_TEST_END)
                    saved = pd.read_parquet(features_path)
                    self.assertEqual(saved.index.min().date().isoformat(), spec["span_start"])
                    self.assertEqual(saved.index.max().date().isoformat(), spec["span_end"])

                    # Second call must be a no-op (resumability).
                    first_mtime = features_path.stat().st_mtime_ns
                    rce.build_variant(features, name)
                    self.assertEqual(features_path.stat().st_mtime_ns, first_mtime, name)
            finally:
                rce.WINDOWS_ROOT = Path(__file__).resolve().parents[1] / "data" / "processed" / "windows"

    def test_build_variant_rebuilds_when_cutoffs_drift(self):
        features = rce.build_extended_features()
        with tempfile.TemporaryDirectory() as tmp:
            rce.WINDOWS_ROOT = Path(tmp)
            try:
                rce.build_variant(features, "long_crisis")
                variant = Path(tmp) / "long_crisis"
                cutoffs_path = variant / "split_cutoffs.json"
                # Drift the on-disk train start so it no longer matches the spec.
                import json
                cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
                cutoffs["train"]["start"] = "2005-02-03"
                cutoffs_path.write_text(json.dumps(cutoffs, indent=2) + "\n", encoding="utf-8")
                # Stale feature matrix that no longer matches the drift either.
                stale = features.loc[pd.Timestamp("2005-02-02"):pd.Timestamp("2022-06-29")]
                stale.to_parquet(variant / "market_features.parquet", engine="pyarrow")

                rce.build_variant(features, "long_crisis")

                new_cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
                self.assertEqual(new_cutoffs["train"]["start"], "2005-02-01")
                saved = pd.read_parquet(variant / "market_features.parquet")
                self.assertEqual(saved.index.min().date().isoformat(), "2005-02-01")
            finally:
                rce.WINDOWS_ROOT = Path(__file__).resolve().parents[1] / "data" / "processed" / "windows"


class ConfigurationCorrectnessTests(unittest.TestCase):
    def test_fixed_eight_seeds_preserved(self):
        self.assertEqual(rce.SEEDS, [7, 13, 17, 23, 29, 37, 41, 53])

    def test_lambda_preserved(self):
        self.assertEqual(rce.LAMBDA, 0.05)

    def test_encoder_architecture_and_hyperparameters_preserved(self):
        cfg = EncoderConfig()
        self.assertEqual(cfg.lookback_window, 20)
        self.assertEqual(cfg.hidden_size, 48)
        self.assertEqual(cfg.latent_dim, 24)
        self.assertEqual(cfg.prediction_hidden_size, 48)
        self.assertEqual(cfg.epochs, 80)
        self.assertEqual(cfg.batch_size, 64)
        self.assertEqual(cfg.learning_rate, 1e-3)
        self.assertEqual(cfg.seed, 7)

    def test_ppo_hyperparameters_preserved(self):
        cfg = PPOConfig()
        self.assertEqual(cfg.learning_rate, 3e-4)
        self.assertEqual(cfg.n_steps, 512)
        self.assertEqual(cfg.batch_size, 64)
        self.assertEqual(cfg.total_timesteps, 20_000)
        self.assertEqual(cfg.evaluation_frequency, 2_000)
        self.assertEqual(cfg.gamma, 0.99)
        self.assertEqual(cfg.gae_lambda, 0.95)
        self.assertEqual(cfg.entropy_coefficient, 0.01)

    def test_transaction_costs_and_ppo_device_defaults_preserved(self):
        from env import PortfolioEnvConfig
        self.assertEqual(PortfolioEnvConfig().transaction_cost_rate, 5e-4)
        # rl_agent.train_policy still defaults to CPU (original behaviour);
        # GPU is opt-in via --device cuda.
        import inspect
        from rl_agent import train_policy
        signature = inspect.signature(train_policy)
        self.assertEqual(signature.parameters["device"].default, "cpu")

    def test_variant_descriptions_distinguish_crisis_exposure(self):
        self.assertEqual(rce.VARIANT_SPLITS["long_normal"]["label"], "B")
        self.assertEqual(rce.VARIANT_SPLITS["long_crisis"]["label"], "C")
        # B and C must share the same train_end and differ only in span_start.
        self.assertEqual(rce.VARIANT_SPLITS["long_normal"]["train_end"],
                         rce.VARIANT_SPLITS["long_crisis"]["train_end"])
        self.assertLess(pd.Timestamp(rce.VARIANT_SPLITS["long_crisis"]["span_start"]),
                        pd.Timestamp(rce.VARIANT_SPLITS["long_normal"]["span_start"]))


if __name__ == "__main__":
    unittest.main()