"""Train and apply the Stage 2 LSTM market-state encoder.

The encoder receives a trailing window of the wide Stage 1 feature matrix and
maps it to a compact latent state.  Its prediction head is trained to predict
the next trading day's per-ticker log returns and realised volatilities.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset


RETURN_FEATURE = "log_return"
VOLATILITY_FEATURE = "realized_volatility_20d"


@dataclass(frozen=True)
class EncoderConfig:
    """Hyperparameters for the LSTM encoder and its training procedure."""

    lookback_window: int = 20
    hidden_size: int = 48
    latent_dim: int = 24
    prediction_hidden_size: int = 48
    learning_rate: float = 1e-3
    epochs: int = 80
    batch_size: int = 64
    seed: int = 7


@dataclass(frozen=True)
class FeatureSchema:
    """Feature and auxiliary-target column names derived from a wide frame."""

    input_columns: tuple[str, ...]
    tickers: tuple[str, ...]
    return_columns: tuple[str, ...]
    volatility_columns: tuple[str, ...]

    @property
    def target_columns(self) -> tuple[str, ...]:
        return self.return_columns + self.volatility_columns


class Standardizer:
    """Column-wise normalisation whose statistics are fit on training data only."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)

    @classmethod
    def fit(cls, values: np.ndarray, name: str) -> "Standardizer":
        if values.ndim != 2 or len(values) == 0:
            raise ValueError(f"Cannot fit {name} standardizer to an empty or non-matrix array.")
        if not np.isfinite(values).all():
            raise ValueError(f"Cannot fit {name} standardizer: training values contain NaN or infinity.")
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        zero_variance = np.flatnonzero(scale == 0)
        if len(zero_variance):
            raise ValueError(
                f"Cannot fit {name} standardizer: zero-variance columns at positions "
                f"{zero_variance.tolist()}."
            )
        return cls(mean, scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = (np.asarray(values, dtype=np.float32) - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise ValueError("Standardisation produced NaN or infinity.")
        return transformed.astype(np.float32, copy=False)

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


def derive_feature_schema(features: pd.DataFrame) -> FeatureSchema:
    """Infer tickers and prediction targets from Stage 1's ``TICKER__feature`` columns."""
    if features.empty:
        raise ValueError("The feature matrix is empty.")
    if not isinstance(features.index, pd.DatetimeIndex):
        raise TypeError("Feature matrix index must be a DatetimeIndex.")
    if not features.index.is_monotonic_increasing or not features.index.is_unique:
        raise ValueError("Feature dates must be unique and strictly chronological.")

    tickers: list[str] = []
    for column in features.columns:
        if "__" not in column:
            raise ValueError(f"Feature column {column!r} does not use '<TICKER>__<feature>' format.")
        ticker, _ = column.split("__", maxsplit=1)
        if ticker not in tickers:
            tickers.append(ticker)
    returns = tuple(f"{ticker}__{RETURN_FEATURE}" for ticker in tickers)
    volatilities = tuple(f"{ticker}__{VOLATILITY_FEATURE}" for ticker in tickers)
    missing = [column for column in (*returns, *volatilities) if column not in features.columns]
    if missing:
        raise ValueError(f"Feature matrix is missing required auxiliary-target columns: {missing}")
    return FeatureSchema(
        input_columns=tuple(str(column) for column in features.columns),
        tickers=tuple(tickers),
        return_columns=returns,
        volatility_columns=volatilities,
    )


def load_split_positions(index: pd.DatetimeIndex, cutoffs_path: Path) -> dict[str, tuple[int, int]]:
    """Map persisted date cutoffs to half-open integer intervals in ``index``."""
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    positions: dict[str, tuple[int, int]] = {}
    split_keys = (("train", "train"), ("validation", "validation"), ("test", "test"))
    for output_name, cutoff_name in split_keys:
        try:
            start = pd.Timestamp(cutoffs[cutoff_name]["start"])
            end = pd.Timestamp(cutoffs[cutoff_name]["end"])
        except KeyError as error:
            raise ValueError(f"Split cutoff file is missing {output_name!r} dates.") from error
        if start not in index or end not in index:
            raise ValueError(f"{output_name} split dates are not present in the feature matrix index.")
        start_position = int(index.get_loc(start))
        end_position = int(index.get_loc(end)) + 1
        if start_position >= end_position:
            raise ValueError(f"{output_name} split is empty.")
        positions[output_name] = (start_position, end_position)

    if not (
        positions["train"][0] == 0
        and positions["train"][1] == positions["validation"][0]
        and positions["validation"][1] == positions["test"][0]
        and positions["test"][1] == len(index)
    ):
        raise ValueError("Split cutoffs must partition the feature matrix without gaps or overlap.")
    return positions


def prediction_anchors(split_positions: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    """Return anchor positions whose next-day labels belong to each named split.

    An anchor at ``t`` uses features through date ``t`` and predicts date
    ``t + 1``.  Therefore validation/test can use prior-split history without
    putting a validation/test *label* in the training set.
    """
    anchors: dict[str, np.ndarray] = {}
    for name, (start, end) in split_positions.items():
        values = np.arange(start - 1, end - 1, dtype=np.int64)
        values = values[values >= 0]
        if len(values) == 0:
            raise ValueError(f"{name} split has no next-day prediction samples.")
        anchors[name] = values
    return anchors


class PredictionWindowDataset(Dataset[tuple[Tensor, Tensor, int]]):
    """Variable-length trailing windows paired with their next-day targets."""

    def __init__(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        anchors: Iterable[int],
        lookback_window: int,
    ) -> None:
        if inputs.ndim != 2 or targets.ndim != 2 or len(inputs) != len(targets):
            raise ValueError("Inputs and targets must be two-dimensional arrays with matching rows.")
        if lookback_window < 1:
            raise ValueError("lookback_window must be positive.")
        self.inputs = inputs
        self.targets = targets
        self.anchors = np.asarray(list(anchors), dtype=np.int64)
        if len(self.anchors) == 0 or self.anchors.min() < 0 or self.anchors.max() >= len(inputs) - 1:
            raise ValueError("Anchors must have a following target row within the feature matrix.")
        self.lookback_window = lookback_window

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor, int]:
        anchor = int(self.anchors[item])
        start = max(0, anchor - self.lookback_window + 1)
        return (
            torch.from_numpy(self.inputs[start : anchor + 1]),
            torch.from_numpy(self.targets[anchor + 1]),
            anchor,
        )


class EncodingWindowDataset(Dataset[tuple[Tensor, int]]):
    """Windows for every observed date, including dates without a future label."""

    def __init__(self, inputs: np.ndarray, lookback_window: int) -> None:
        if inputs.ndim != 2 or len(inputs) == 0:
            raise ValueError("Inputs must be a non-empty two-dimensional array.")
        self.inputs = inputs
        self.lookback_window = lookback_window

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, item: int) -> tuple[Tensor, int]:
        start = max(0, item - self.lookback_window + 1)
        return torch.from_numpy(self.inputs[start : item + 1]), item


def collate_prediction_batch(batch: list[tuple[Tensor, Tensor, int]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Right-pad variable windows while retaining each sequence's real length."""
    windows, targets, anchors = zip(*batch, strict=True)
    lengths = torch.tensor([len(window) for window in windows], dtype=torch.long)
    return (
        pad_sequence(windows, batch_first=True),
        lengths,
        torch.stack(targets),
        torch.tensor(anchors, dtype=torch.long),
    )


def collate_encoding_batch(batch: list[tuple[Tensor, int]]) -> tuple[Tensor, Tensor, Tensor]:
    windows, positions = zip(*batch, strict=True)
    lengths = torch.tensor([len(window) for window in windows], dtype=torch.long)
    return pad_sequence(windows, batch_first=True), lengths, torch.tensor(positions, dtype=torch.long)


class LSTMEncoder(nn.Module):
    """A single LSTM followed by a learned compact market-state projection."""

    def __init__(self, input_dim: int, hidden_size: int, latent_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_size, batch_first=True)
        self.projection = nn.Sequential(nn.Linear(hidden_size, latent_dim), nn.Tanh())

    def forward(self, windows: Tensor, lengths: Tensor) -> Tensor:
        packed = pack_padded_sequence(windows, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.projection(hidden[-1])


class MarketStateModel(nn.Module):
    """LSTM encoder plus the auxiliary next-day prediction head."""

    def __init__(self, input_dim: int, target_dim: int, config: EncoderConfig) -> None:
        super().__init__()
        self.encoder = LSTMEncoder(input_dim, config.hidden_size, config.latent_dim)
        self.prediction_head = nn.Sequential(
            nn.Linear(config.latent_dim, config.prediction_hidden_size),
            nn.ReLU(),
            nn.Linear(config.prediction_hidden_size, target_dim),
        )

    def forward(self, windows: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.encoder(windows, lengths)
        return latent, self.prediction_head(latent)


def make_prediction_loader(
    inputs: np.ndarray,
    targets: np.ndarray,
    anchors: np.ndarray,
    config: EncoderConfig,
) -> DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Create chronological batches; no random shuffling is used for time series."""
    dataset = PredictionWindowDataset(inputs, targets, anchors, config.lookback_window)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_prediction_batch)


def _mean_loss(
    model: MarketStateModel,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_squared_error = 0.0
    total_values = 0
    for windows, lengths, targets, _ in loader:
        windows, lengths, targets = windows.to(device), lengths.to(device), targets.to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            _, predictions = model(windows, lengths)
            loss = criterion(predictions, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite encoder loss encountered.")
            if is_training:
                loss.backward()
                optimizer.step()
        total_squared_error += float(loss.detach().cpu()) * targets.numel()
        total_values += targets.numel()
    return total_squared_error / total_values


def train_model(
    model: MarketStateModel,
    train_loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    validation_loader: DataLoader[tuple[Tensor, Tensor, Tensor, Tensor]],
    config: EncoderConfig,
    device: torch.device,
) -> tuple[pd.DataFrame, int]:
    """Optimise MSE and restore the parameters with the lowest validation loss."""
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_validation_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    for epoch in range(1, config.epochs + 1):
        train_loss = _mean_loss(model, train_loader, criterion, device, optimizer)
        validation_loss = _mean_loss(model, validation_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {name: parameter.detach().cpu().clone() for name, parameter in model.state_dict().items()}
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}")
    if best_state is None:  # pragma: no cover - epochs is validated before training
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch


@torch.no_grad()
def encode_all_dates(
    model: MarketStateModel,
    inputs: np.ndarray,
    config: EncoderConfig,
    device: torch.device,
) -> np.ndarray:
    """Encode every input date, preserving the input row order exactly."""
    loader = DataLoader(
        EncodingWindowDataset(inputs, config.lookback_window),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_encoding_batch,
    )
    model.eval()
    latent_rows: list[np.ndarray] = []
    expected_position = 0
    for windows, lengths, positions in loader:
        if not torch.equal(positions, torch.arange(expected_position, expected_position + len(positions))):
            raise RuntimeError("Encoding loader changed chronological row order.")
        latent = model.encoder(windows.to(device), lengths.to(device)).cpu().numpy()
        if not np.isfinite(latent).all():
            raise FloatingPointError("Encoder produced NaN or infinity in latent states.")
        latent_rows.append(latent)
        expected_position += len(positions)
    result = np.vstack(latent_rows)
    if result.shape != (len(inputs), config.latent_dim):
        raise RuntimeError(f"Latent output has shape {result.shape}; expected {(len(inputs), config.latent_dim)}.")
    return result


def plot_loss_curves(history: pd.DataFrame, output_path: Path) -> None:
    """Save train/validation MSE curves for the report."""
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(history["epoch"], history["train_loss"], label="Train")
    axis.plot(history["epoch"], history["validation_loss"], label="Validation")
    axis.set(xlabel="Epoch", ylabel="MSE (train-standardized targets)", title="Encoder auxiliary prediction loss")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def pca_2d(values: np.ndarray) -> np.ndarray:
    """Compute a deterministic two-dimensional PCA projection without extra dependencies."""
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("PCA requires at least two latent rows.")
    if not np.isfinite(values).all():
        raise ValueError("PCA input contains NaN or infinity.")
    centered = values - values.mean(axis=0, keepdims=True)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    components = right_vectors[: min(2, right_vectors.shape[0])]
    projected = centered @ components.T
    if projected.shape[1] == 1:
        projected = np.column_stack((projected[:, 0], np.zeros(len(projected))))
    return projected


def plot_test_latent_pca(
    latent_states: np.ndarray,
    test_slice: slice,
    raw_features: pd.DataFrame,
    volatility_columns: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save test latents coloured by same-day realised volatility averaged over tickers."""
    import matplotlib.pyplot as plt

    test_latents = latent_states[test_slice]
    realised_market_volatility = raw_features.iloc[test_slice].loc[:, volatility_columns].mean(axis=1).to_numpy()
    if len(test_latents) != len(realised_market_volatility) or not np.isfinite(realised_market_volatility).all():
        raise ValueError("Test latent rows and realised market volatility must be aligned and finite.")
    projection = pca_2d(test_latents)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5.5))
    points = axis.scatter(
        projection[:, 0], projection[:, 1], c=realised_market_volatility, cmap="viridis", s=22, alpha=0.85
    )
    colorbar = figure.colorbar(points, ax=axis)
    colorbar.set_label("Mean realised volatility (20-day, across tickers)")
    axis.set(xlabel="PC 1", ylabel="PC 2", title="Test-set latent states coloured by realised market volatility")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def set_seed(seed: int) -> None:
    """Set all local random seeds used by training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_artifacts(
    features_path: Path,
    cutoffs_path: Path,
    output_directory: Path,
    figures_directory: Path,
    config: EncoderConfig,
    device_name: str,
) -> dict[str, object]:
    """Train the encoder and write weights, log, latents, and diagnostics."""
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must all be positive.")
    set_seed(config.seed)
    features = pd.read_parquet(features_path)
    schema = derive_feature_schema(features)
    numeric_features = features.loc[:, schema.input_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(numeric_features).all():
        raise ValueError("market_features.parquet contains NaN or infinity; repair Stage 1 data first.")
    split_positions = load_split_positions(features.index, cutoffs_path)
    anchors = prediction_anchors(split_positions)
    train_start, train_end = split_positions["train"]
    input_scaler = Standardizer.fit(numeric_features[train_start:train_end], "input")
    target_values = features.loc[:, schema.target_columns].to_numpy(dtype=np.float32)
    # These are exactly the training labels for the train anchors: positions 1..train_end-1.
    target_scaler = Standardizer.fit(target_values[anchors["train"] + 1], "target")
    standard_inputs = input_scaler.transform(numeric_features)
    standard_targets = target_scaler.transform(target_values)

    print("DEBUG CUDA available:", torch.cuda.is_available(), flush=True)
    print("DEBUG CUDA count:", torch.cuda.device_count(), flush=True)
    print("DEBUG CUDA version:", torch.version.cuda, flush=True)

    if torch.cuda.is_available():
        print("DEBUG GPU:", torch.cuda.get_device_name(0), flush=True)
        test_tensor = torch.tensor([1.0], device="cuda")
        print("DEBUG tensor:", test_tensor, flush=True)

    device = torch.device(device_name)

    print("DEBUG device:", device, flush=True)
    print("DEBUG creating model...", flush=True)

    model = MarketStateModel(
        len(schema.input_columns),
        len(schema.target_columns),
        config
    )

    print("DEBUG model created on CPU", flush=True)

    model = model.to(device)

    print("DEBUG model moved to:", next(model.parameters()).device, flush=True)
    train_loader = make_prediction_loader(standard_inputs, standard_targets, anchors["train"], config)
    validation_loader = make_prediction_loader(standard_inputs, standard_targets, anchors["validation"], config)
    history, best_epoch = train_model(model, train_loader, validation_loader, config, device)
    criterion = nn.MSELoss(reduction="mean")
    final_train_loss = _mean_loss(model, train_loader, criterion, device)
    final_validation_loss = _mean_loss(model, validation_loader, criterion, device)
    latents = encode_all_dates(model, standard_inputs, config, device)

    output_directory.mkdir(parents=True, exist_ok=True)
    latent_columns = [f"z_{dimension:02d}" for dimension in range(config.latent_dim)]
    latent_frame = pd.DataFrame(latents, index=features.index.copy(), columns=latent_columns)
    latent_frame.index.name = features.index.name or "date"
    latent_path = output_directory / "latent_states.parquet"
    latent_frame.to_parquet(latent_path, engine="pyarrow")
    log_path = output_directory / "encoder_training_log.csv"
    history.to_csv(log_path, index=False)
    weights_path = output_directory / "encoder.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "schema": asdict(schema),
            "input_scaler": input_scaler.state_dict(),
            "target_scaler": target_scaler.state_dict(),
            "split_positions": split_positions,
        },
        weights_path,
    )
    plot_loss_curves(history, figures_directory / "encoder_loss_curves.png")
    test_start, test_end = split_positions["test"]
    plot_test_latent_pca(
        latents, slice(test_start, test_end), features, schema.volatility_columns, figures_directory / "latent_states_test_pca.png"
    )
    return {
        "final_train_loss": final_train_loss,
        "final_validation_loss": final_validation_loss,
        "best_epoch": best_epoch,
        "latent_dimension": config.latent_dim,
        "days_encoded": len(latent_frame),
        "latent_path": str(latent_path),
        "weights_path": str(weights_path),
        "log_path": str(log_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Stage 2 LSTM market-state encoder.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/market_features.parquet"))
    parser.add_argument("--cutoffs", type=Path, default=Path("data/processed/split_cutoffs.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--lookback-window", type=int, default=EncoderConfig.lookback_window)
    parser.add_argument("--hidden-size", type=int, default=EncoderConfig.hidden_size)
    parser.add_argument("--latent-dim", type=int, default=EncoderConfig.latent_dim)
    parser.add_argument("--epochs", type=int, default=EncoderConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=EncoderConfig.batch_size)
    parser.add_argument("--learning-rate", type=float, default=EncoderConfig.learning_rate)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EncoderConfig(
        lookback_window=args.lookback_window,
        hidden_size=args.hidden_size,
        latent_dim=args.latent_dim,
        prediction_hidden_size=EncoderConfig.prediction_hidden_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    summary = build_artifacts(
        args.features, args.cutoffs, args.output_dir, args.figures_dir, config, args.device
    )
    print(
        "Encoder summary: "
        f"final train loss={summary['final_train_loss']:.6f}, "
        f"final val loss={summary['final_validation_loss']:.6f}, "
        f"latent dimension={summary['latent_dimension']}, "
        f"days encoded={summary['days_encoded']}"
    )


if __name__ == "__main__":
    main()
