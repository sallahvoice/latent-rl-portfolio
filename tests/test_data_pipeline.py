import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_pipeline import (  # noqa: E402
    PipelineConfig,
    chronological_splits,
    clean_and_align,
    engineer_features,
    load_market_data,
)


class DataPipelineTests(unittest.TestCase):
    def test_combined_csv_becomes_complete_wide_feature_matrix(self):
        dates = pd.bdate_range("2020-01-01", periods=80)
        rows = []
        for ticker, offset in (("AAPL", 0.0), ("MSFT", 15.0)):
            for position, date in enumerate(dates):
                if ticker == "MSFT" and position == 35:
                    continue  # a one-day gap is bounded-filled
                rows.append(
                    {
                        "Date": date,
                        "Open": 100 + offset + position,
                        "High": 101 + offset + position,
                        "Low": 99 + offset + position,
                        "Close": 100 + offset + position,
                        "Volume": 1_000_000 + 100 * position + offset,
                        "Name": ticker,
                    }
                )

        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "all_stocks_5yr.csv"
            pd.DataFrame(rows).to_csv(source, index=False)
            market_data = load_market_data(source, ("AAPL", "MSFT"))
            aligned, metadata = clean_and_align(
                market_data, PipelineConfig(("AAPL", "MSFT"), 0.05, 3)
            )

        features = engineer_features(aligned, metadata["included_tickers"])
        splits = chronological_splits(features.index)

        self.assertEqual(metadata["included_tickers"], ["AAPL", "MSFT"])
        self.assertEqual(features.shape[1], 8)
        self.assertEqual(features.isna().sum().sum(), 0)
        self.assertEqual(splits["train"]["rows"] + splits["validation"]["rows"] + splits["test"]["rows"], len(features))
        self.assertLess(splits["train"]["end"], splits["validation"]["start"])
        self.assertLess(splits["validation"]["end"], splits["test"]["start"])


if __name__ == "__main__":
    unittest.main()
