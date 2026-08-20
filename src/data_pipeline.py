"""Build the Stage 1 market-data dataset.

The pipeline accepts either the combined ``all_stocks_5yr.csv`` published by
Kaggle or individual ticker CSV files.  It produces a date-indexed, wide
feature matrix and chronological split cutoffs for every later stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


DATASET_ID = "camnugent/sandp500"
DEFAULT_TICKERS = ("AAPL", "MSFT", "NVDA", "JPM", "GS", "KO", "PG", "XOM")
FEATURES = (
    "log_return",
    "realized_volatility_20d",
    "momentum_10d",
    "volume_zscore_20d",
)
REQUIRED_FIELDS = ("date", "close", "volume")


@dataclass(frozen=True)
class PipelineConfig:
    tickers: tuple[str, ...]
    missing_threshold: float
    max_forward_fill_days: int


def _normalise_column_name(name: object) -> str:
    return "".join(character for character in str(name).lower() if character.isalnum())


def _find_column(columns: Iterable[object], candidates: Sequence[str]) -> object | None:
    normalised_columns = {_normalise_column_name(column): column for column in columns}
    for candidate in candidates:
        if candidate in normalised_columns:
            return normalised_columns[candidate]
    return None


def _canonicalise_csv(path: Path) -> pd.DataFrame:
    """Read one source CSV into Date/Ticker/Close/Volume canonical columns."""
    source = pd.read_csv(path)
    date_column = _find_column(source.columns, ("date", "datetime", "timestamp"))
    close_column = _find_column(source.columns, ("adjclose", "adjustedclose", "close"))
    volume_column = _find_column(source.columns, ("volume",))
    ticker_column = _find_column(source.columns, ("ticker", "symbol", "name"))

    missing_columns = [
        field
        for field, column in (("date", date_column), ("close", close_column), ("volume", volume_column))
        if column is None
    ]
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing_columns)}")

    if ticker_column is None:
        inferred_ticker = path.stem.upper().replace("_", "").replace("-", "")
        if not inferred_ticker.isalpha() or len(inferred_ticker) > 6:
            raise ValueError(
                f"{path} has no ticker column; use a ticker-named file such as AAPL.csv."
            )
        tickers = pd.Series(inferred_ticker, index=source.index)
    else:
        tickers = source[ticker_column]

    canonical = pd.DataFrame(
        {
            "date": pd.to_datetime(source[date_column], errors="coerce"),
            "ticker": tickers.astype("string").str.upper().str.strip(),
            "close": pd.to_numeric(source[close_column], errors="coerce"),
            "volume": pd.to_numeric(source[volume_column], errors="coerce"),
        }
    )
    return canonical


def load_market_data(input_path: Path, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Load the selected tickers from one combined CSV or a directory of CSVs."""
    paths = sorted(input_path.glob("*.csv")) if input_path.is_dir() else [input_path]
    if not paths:
        raise FileNotFoundError(f"No CSV files found at {input_path}")
    missing_paths = [str(path) for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Input CSV not found: {', '.join(missing_paths)}")

    frames = [_canonicalise_csv(path) for path in paths]
    market_data = pd.concat(frames, ignore_index=True)
    market_data = market_data[market_data["ticker"].isin(tickers)].copy()
    market_data = market_data.dropna(subset=["date", "ticker"])
    market_data = market_data.sort_values(["ticker", "date"])
    # Duplicate observations are not independently useful.  Keep the last
    # source row deterministically, then let the quality report expose gaps.
    return market_data.drop_duplicates(["ticker", "date"], keep="last")


def download_dataset(raw_directory: Path) -> Path:
    """Download the Kaggle source once and retain its combined CSV in data/raw."""
    try:
        import kagglehub
    except ImportError as error:  # pragma: no cover - exercised by CLI users
        raise RuntimeError(
            "Downloading requires kagglehub. Run `python -m pip install -r requirements.txt`."
        ) from error

    raw_directory.mkdir(parents=True, exist_ok=True)
    destination = raw_directory / "all_stocks_5yr.csv"
    if destination.exists():
        return destination

    downloaded_directory = Path(kagglehub.dataset_download(DATASET_ID))
    candidates = sorted(downloaded_directory.rglob("all_stocks_5yr.csv"))
    if not candidates:
        candidates = sorted(downloaded_directory.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV was found in downloaded dataset {downloaded_directory}")
    shutil.copy2(candidates[0], destination)
    return destination


def _missing_pct(values: pd.DataFrame) -> dict[str, float]:
    return {
        ticker: round(float(values[ticker].isna().mean() * 100), 3)
        for ticker in values.columns
    }


def clean_and_align(market_data: pd.DataFrame, config: PipelineConfig) -> tuple[pd.DataFrame, dict]:
    """Align price and volume by date after bounded gap filling and exclusions."""
    if market_data.empty:
        raise ValueError("None of the requested tickers were present in the source data.")

    available_tickers = set(market_data["ticker"].dropna().unique())
    unavailable_tickers = [ticker for ticker in config.tickers if ticker not in available_tickers]
    raw_frames = {
        field: market_data.pivot(index="date", columns="ticker", values=field).reindex(columns=config.tickers)
        for field in ("close", "volume")
    }
    raw_missing = {
        field: _missing_pct(frame.loc[:, [ticker for ticker in config.tickers if ticker in available_tickers]])
        for field, frame in raw_frames.items()
    }
    # A ticker must meet the threshold for every feature input.  Missing days
    # are measured over the union of observed trading dates before filling.
    dropped_for_missing = []
    kept_tickers = []
    for ticker in config.tickers:
        if ticker not in available_tickers:
            continue
        is_excessively_missing = any(raw_frames[field][ticker].isna().mean() > config.missing_threshold for field in REQUIRED_FIELDS[1:])
        if is_excessively_missing:
            dropped_for_missing.append(ticker)
        else:
            kept_tickers.append(ticker)
    if not kept_tickers:
        raise ValueError("All requested tickers exceeded the missing-data threshold.")

    filled_frames = {
        field: raw_frames[field][kept_tickers].sort_index().ffill(limit=config.max_forward_fill_days)
        for field in ("close", "volume")
    }
    valid_dates = filled_frames["close"].notna().all(axis=1) & filled_frames["volume"].notna().all(axis=1)
    aligned = pd.concat({field: frame.loc[valid_dates] for field, frame in filled_frames.items()}, axis=1)
    aligned.index.name = "date"

    metadata = {
        "requested_tickers": list(config.tickers),
        "included_tickers": kept_tickers,
        "unavailable_tickers": unavailable_tickers,
        "dropped_for_missing_data": dropped_for_missing,
        "raw_missing_percent": raw_missing,
        "missing_threshold_percent": round(config.missing_threshold * 100, 3),
        "max_forward_fill_days": config.max_forward_fill_days,
        "aligned_rows_before_feature_warmup": int(len(aligned)),
    }
    return aligned, metadata


def engineer_features(aligned: pd.DataFrame, tickers: Iterable[str]) -> pd.DataFrame:
    """Compute only past-looking return, volatility, momentum and volume features."""
    feature_frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        close = aligned[("close", ticker)]
        volume = aligned[("volume", ticker)]
        log_return = np.log(close).diff()
        volume_mean = volume.rolling(window=20, min_periods=20).mean()
        volume_std = volume.rolling(window=20, min_periods=20).std(ddof=0).replace(0, np.nan)
        feature_frames[ticker] = pd.DataFrame(
            {
                "log_return": log_return,
                "realized_volatility_20d": log_return.rolling(window=20, min_periods=20).std(ddof=0),
                "momentum_10d": close.pct_change(periods=10, fill_method=None),
                "volume_zscore_20d": (volume - volume_mean) / volume_std,
            },
            index=aligned.index,
        )

    wide = pd.concat(feature_frames, axis=1)
    wide.columns = [f"{ticker}__{feature}" for ticker, feature in wide.columns]
    # A single matrix requires a fully observed feature vector for every date.
    return wide.dropna(how="any")


def chronological_splits(index: pd.DatetimeIndex) -> dict[str, object]:
    """Return non-overlapping 70/15/15 chronological boundaries."""
    if len(index) < 3:
        raise ValueError("At least three processed dates are required for train/validation/test splits.")
    train_end_position = int(len(index) * 0.70)
    validation_end_position = int(len(index) * 0.85)
    if train_end_position == 0 or validation_end_position == train_end_position or validation_end_position == len(index):
        raise ValueError("Not enough rows to make non-empty 70/15/15 chronological splits.")

    return {
        "method": "chronological_no_shuffle",
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "total_rows": int(len(index)),
        "train": {"start": index[0].date().isoformat(), "end": index[train_end_position - 1].date().isoformat(), "rows": train_end_position},
        "validation": {"start": index[train_end_position].date().isoformat(), "end": index[validation_end_position - 1].date().isoformat(), "rows": validation_end_position - train_end_position},
        "test": {"start": index[validation_end_position].date().isoformat(), "end": index[-1].date().isoformat(), "rows": len(index) - validation_end_position},
    }


def feature_statistics(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = {}
    for feature in FEATURES:
        columns = [column for column in features.columns if column.endswith(f"__{feature}")]
        values = features[columns].to_numpy().ravel()
        grouped[feature] = {
            "count": int(np.isfinite(values).sum()),
            "mean": round(float(np.nanmean(values)), 8),
            "std": round(float(np.nanstd(values)), 8),
            "min": round(float(np.nanmin(values)), 8),
            "max": round(float(np.nanmax(values)), 8),
        }
    return grouped


def build_summary(features: pd.DataFrame, metadata: dict, splits: dict) -> dict:
    return {
        "date_range": {
            "start": features.index.min().date().isoformat(),
            "end": features.index.max().date().isoformat(),
            "processed_trading_days": int(len(features)),
        },
        "tickers": {
            "included": metadata["included_tickers"],
            "unavailable": metadata["unavailable_tickers"],
            "dropped_for_missing_data": metadata["dropped_for_missing_data"],
        },
        "raw_missing_percent": metadata["raw_missing_percent"],
        "processing": {
            "missing_threshold_percent": metadata["missing_threshold_percent"],
            "max_forward_fill_days": metadata["max_forward_fill_days"],
            "aligned_rows_before_feature_warmup": metadata["aligned_rows_before_feature_warmup"],
            "output_shape": [int(features.shape[0]), int(features.shape[1])],
            "column_format": "<TICKER>__<feature>",
        },
        "feature_statistics": feature_statistics(features),
        "splits": splits,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 1 portfolio features from Kaggle market data.")
    parser.add_argument("--input", type=Path, default=Path("data/raw"), help="CSV file or directory of CSV files (default: data/raw).")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Directory for Parquet, split cutoffs and summary.")
    parser.add_argument("--download", action="store_true", help="Download the Kaggle dataset to data/raw when no local input is supplied.")
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS), help="Ticker symbols to retain.")
    parser.add_argument("--missing-threshold", type=float, default=0.05, help="Maximum pre-fill missing fraction per input field (default: 0.05).")
    parser.add_argument("--max-forward-fill-days", type=int, default=3, help="Maximum consecutive trading-date gaps to forward-fill (default: 3).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.missing_threshold < 1:
        raise ValueError("--missing-threshold must be in [0, 1).")
    if args.max_forward_fill_days < 0:
        raise ValueError("--max-forward-fill-days must be non-negative.")

    tickers = tuple(dict.fromkeys(ticker.upper() for ticker in args.tickers))
    config = PipelineConfig(tickers, args.missing_threshold, args.max_forward_fill_days)
    input_path = args.input
    if args.download:
        input_path = download_dataset(Path("data/raw"))

    market_data = load_market_data(input_path, tickers)
    aligned, metadata = clean_and_align(market_data, config)
    features = engineer_features(aligned, metadata["included_tickers"])
    if features.empty:
        raise ValueError("No rows remain after feature warm-up and complete-case filtering.")
    splits = chronological_splits(features.index)
    summary = build_summary(features, metadata, splits)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.output_dir / "market_features.parquet", engine="pyarrow")
    (args.output_dir / "split_cutoffs.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
