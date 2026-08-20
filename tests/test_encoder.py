"""Behavioural tests for the Stage 2 LSTM encoder data and output contracts."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from encoder import (  # noqa: E402
    EncoderConfig,
    MarketStateModel,
    PredictionWindowDataset,
    Standardizer,
    derive_feature_schema,
    encode_all_dates,
    prediction_anchors,
)


def synthetic_features(rows: int = 48) -> pd.DataFrame:
    """Make a finite, non-constant two-ticker Stage 1-style feature frame."""
    dates = pd.bdate_range("2020-01-01", periods=rows)
    data: dict[str, np.ndarray] = {}
    position = np.arange(rows, dtype=np.float32)
    for ticker, offset in (("AAA", 0.0), ("BBB", 0.3)):
        data[f"{ticker}__log_return"] = np.sin(position / 3 + offset) / 100
        data[f"{ticker}__realized_volatility_20d"] = 0.01 + position / 10000 + offset / 100
        data[f"{ticker}__momentum_10d"] = np.cos(position / 5 + offset) / 10
        data[f"{ticker}__volume_zscore_20d"] = np.sin(position / 7 + offset)
    return pd.DataFrame(data, index=dates)


class EncoderTests(unittest.TestCase):
    def test_lstm_output_shape_and_latents_are_finite(self):
        features = synthetic_features()
        schema = derive_feature_schema(features)
        inputs = features.loc[:, schema.input_columns].to_numpy(dtype=np.float32)
        targets = features.loc[:, schema.target_columns].to_numpy(dtype=np.float32)
        input_standardizer = Standardizer.fit(inputs[:30], "input")
        target_standardizer = Standardizer.fit(targets[1:30], "target")
        config = EncoderConfig(lookback_window=7, hidden_size=10, latent_dim=5, prediction_hidden_size=8, batch_size=9)
        model = MarketStateModel(inputs.shape[1], targets.shape[1], config)

        latents = encode_all_dates(model, input_standardizer.transform(inputs), config, torch.device("cpu"))

        self.assertEqual(latents.shape, (len(features), config.latent_dim))
        self.assertTrue(np.isfinite(latents).all())
        # A target-scaling shape mismatch must be observable rather than hidden.
        self.assertEqual(target_standardizer.transform(targets).shape[1], len(schema.target_columns))

    def test_windows_and_split_anchors_preserve_chronological_alignment(self):
        inputs = np.column_stack((np.arange(12, dtype=np.float32), np.arange(12, dtype=np.float32) + 100))
        targets = inputs + 1_000
        dataset = PredictionWindowDataset(inputs, targets, anchors=[0, 4, 8], lookback_window=3)

        first_window, first_target, first_anchor = dataset[0]
        middle_window, middle_target, middle_anchor = dataset[1]
        self.assertEqual(first_anchor, 0)
        self.assertEqual(first_window[:, 0].tolist(), [0.0])
        self.assertEqual(first_target[0].item(), 1_001.0)  # target is exactly next day, not same day.
        self.assertEqual(middle_anchor, 4)
        self.assertEqual(middle_window[:, 0].tolist(), [2.0, 3.0, 4.0])
        self.assertEqual(middle_target[0].item(), 1_005.0)

        anchors = prediction_anchors({"train": (0, 6), "validation": (6, 9), "test": (9, 12)})
        self.assertEqual(anchors["train"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(anchors["validation"].tolist(), [5, 6, 7])
        self.assertEqual(anchors["test"].tolist(), [8, 9, 10])


if __name__ == "__main__":
    unittest.main()
