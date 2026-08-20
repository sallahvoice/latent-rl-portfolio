"""Stage 5 baselines: buy-and-hold and Gaussian HMM regime-switching.

Both baselines are evaluated on the identical test split used for the RL agent
(2017-05-15 to 2018-02-07, 186 trading days).  Both run through the same
:class:`env.PortfolioEnv` step loop so returns, transaction costs, and turnover
accounting are exactly comparable to Stage 4 results.

Buy-and-hold
------------
Equal weight across the 8 tickers (no cash), set once on the first action and
then kept by passing *current_weights* as the action on every subsequent step.
The env's simplex projection preserves natural weight drift from price returns,
so this is a true passive hold — not a daily-rebalanced portfolio.

HMM regime-switching
--------------------
A 2- or 3-state Gaussian HMM is fit (train split only) on two aggregate
cross-sectional features:
  - mean_log_return: mean of per-ticker log returns across all 8 tickers
  - mean_realised_vol: mean of per-ticker 20-day realized volatility

States are sorted by their mean realized-volatility level (ascending).  The
mapping from state to equity fraction is explicit and hard-coded:

  n_states=2: [1.00, 0.10]   (low-vol → fully invested; high-vol → 10% equity)
  n_states=3: [1.00, 0.50, 0.10]

Within the equity fraction, weight is distributed equally across all 8 tickers.
The remainder goes to cash.  On each test step the HMM decodes the current
observation and the pre-computed equity-fraction action is applied.

The HMM is fit once on train features only; it is then used to decode both the
train and test observation sequences.  No information from the test set leaks
into the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from env import (
    EnvironmentData,
    PortfolioEnv,
    PortfolioEnvConfig,
    load_environment_data,
)

TRADING_DAYS_PER_YEAR = 252

# Explicit equity fractions per volatility-ranked state (ascending vol order)
_EQUITY_FRACTIONS: dict[int, list[float]] = {
    2: [1.00, 0.10],
    3: [1.00, 0.50, 0.10],
    4: [1.00, 0.60, 0.30, 0.10],
}


def apply_stickiness(transmat: np.ndarray, stickiness: float) -> np.ndarray:
    """Blend a fitted transition matrix with an identity matrix to bias toward self-transitions.

    ``stickiness=0.0`` returns the original *transmat* unchanged.
    ``stickiness=1.0`` returns a fully absorbing identity matrix.

    Rows are renormalised to sum to 1 after blending.
    """
    n_states = transmat.shape[0]
    identity = np.eye(n_states)
    blended = (1.0 - stickiness) * transmat + stickiness * identity
    row_sums = blended.sum(axis=1, keepdims=True)
    return blended / row_sums


# ---------------------------------------------------------------------------
# Shared environment factory
# ---------------------------------------------------------------------------


def make_test_environment(data: EnvironmentData, cutoffs_path: Path) -> tuple[PortfolioEnv, int]:
    """Build a *test-only* rollout environment and return the start index.

    The construction mirrors :func:`rl_agent.make_full_validation_environment`:
    the train_start is set to ``test_start - 1`` so the environment's first
    observation is the final pre-test latent state, and the first *action*
    earns the first test-period return.  train_end is ``test_end`` (exclusive),
    making the entire episode exactly ``test_rows`` steps long.

    Parameters
    ----------
    data:
        Validated environment data from :func:`env.load_environment_data`.
    cutoffs_path:
        Path to ``split_cutoffs.json`` produced by Stage 1.

    Returns
    -------
    env:
        A :class:`env.PortfolioEnv` whose only valid episode spans the full
        test period.
    start_index:
        The positional index of the last pre-test observation (passed to
        :meth:`env.PortfolioEnv.reset` via ``options={"start_index": …}``).
    """
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    try:
        test_start_date = pd.Timestamp(cutoffs["test"]["start"])
        test_end_date = pd.Timestamp(cutoffs["test"]["end"])
    except KeyError as exc:
        raise ValueError("split_cutoffs.json is missing test start/end dates.") from exc

    index = data.dates
    if test_start_date not in index or test_end_date not in index:
        raise ValueError("Test cutoff dates are not present in the aligned data index.")

    test_start_pos = int(index.get_loc(test_start_date))
    test_end_pos = int(index.get_loc(test_end_date))
    episode_length = test_end_pos - test_start_pos + 1  # inclusive

    if test_start_pos == 0:
        raise ValueError("Test split must not start at position 0 — no preceding observation exists.")

    env = PortfolioEnv(
        latent_states=data.latent_states,
        log_returns=data.log_returns,
        train_start=test_start_pos - 1,
        train_end=test_end_pos + 1,  # half-open: [start, end)
        config=PortfolioEnvConfig(episode_length=episode_length, transaction_cost_rate=5e-4),
        dates=data.dates,
    )
    start_index = test_start_pos - 1
    return env, start_index


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Annualized Sharpe ratio (zero risk-free rate, unbiased std).

    Returns 0.0 when the strategy has negligible variance (e.g. all-cash).
    """
    values = np.asarray(daily_returns, dtype=np.float64)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Sharpe requires at least two finite daily returns.")
    std = float(values.std(ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * values.mean() / std)


@dataclass
class RolloutResult:
    """Step-level outputs from a single test-period policy rollout."""

    dates: list[str | None]
    net_returns: np.ndarray        # daily net returns (after transaction cost)
    turnovers: np.ndarray          # L1 weight change per step
    target_weights: np.ndarray     # (T, n_assets) weights applied each step

    @property
    def cumulative_return(self) -> float:
        return float(np.prod(1.0 + self.net_returns) - 1.0)

    @property
    def sharpe(self) -> float:
        return annualized_sharpe(self.net_returns)

    @property
    def mean_turnover(self) -> float:
        return float(np.mean(self.turnovers))

    def summary(self) -> dict[str, Any]:
        return {
            "date_start": self.dates[0],
            "date_end": self.dates[-1],
            "n_steps": len(self.net_returns),
            "cumulative_return": round(self.cumulative_return, 6),
            "annualized_sharpe": round(self.sharpe, 6),
            "mean_daily_turnover": round(self.mean_turnover, 6),
        }


def rollout(env: PortfolioEnv, start_index: int, action_fn: Any) -> RolloutResult:
    """Execute one full episode in *env* using *action_fn* to supply actions.

    Parameters
    ----------
    env:
        A freshly constructed :class:`env.PortfolioEnv`.
    start_index:
        Passed to ``env.reset(options={"start_index": start_index})``.
    action_fn:
        Callable ``(observation: np.ndarray, step: int) -> np.ndarray``.
        The step counter starts at 0.

    Returns
    -------
    RolloutResult with per-step diagnostics.
    """
    observation, _ = env.reset(options={"start_index": start_index})
    dates: list[str | None] = []
    net_returns: list[float] = []
    turnovers: list[float] = []
    weights: list[np.ndarray] = []

    step = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = action_fn(observation, step)
        observation, reward, terminated, truncated, info = env.step(action)
        dates.append(info["date"])
        # Always record the *actual* net_return for metric computation, not the
        # shaped RL reward.  When turnover_penalty_lambda=0 (all baseline envs)
        # info["net_return"] == reward.  When lambda>0 the shaped reward is
        # lower than the true return, so using reward here would understate
        # capital performance and make the penalised RL look worse than it is.
        net_returns.append(float(info["net_return"]))
        turnovers.append(float(info["turnover"]))
        weights.append(np.asarray(info["target_weights"], dtype=np.float64))
        step += 1

    if not net_returns:
        raise RuntimeError("Rollout produced zero steps — check environment episode length.")

    return RolloutResult(
        dates=dates,
        net_returns=np.asarray(net_returns, dtype=np.float64),
        turnovers=np.asarray(turnovers, dtype=np.float64),
        target_weights=np.vstack(weights),
    )


# ---------------------------------------------------------------------------
# Buy-and-hold baseline
# ---------------------------------------------------------------------------


def buy_and_hold_action_fn(n_tickers: int) -> Any:
    """Return a stateful action function for the buy-and-hold policy.

    On step 0 the agent sets equal weights across all tickers with zero cash.
    On subsequent steps it passes ``env.current_weights`` directly — but since
    the function has no access to the env's internal state, we return the
    equal-weight vector every time and rely on the env's natural drift to
    propagate holdings.  Passing a *constant* equal-weight action is equivalent
    to daily rebalancing, which is *not* buy-and-hold.

    The correct approach is to capture the post-return weights from the env's
    ``info["target_weights"]`` at each step and feed them back — but the action
    function API here only receives ``(observation, step)``.  We therefore use
    a closure that stores the last applied weights and updates them from
    ``info``.  Since we need the previous step's *post-return* weights (i.e.
    the drifted weights before the next trade), we read them from the
    ``PortfolioEnv.current_weights`` attribute directly.

    To keep the function signature clean for ``rollout()``, we return a class-
    based callable that holds a reference to the environment.
    """
    raise NotImplementedError("Use BuyAndHoldPolicy instead.")


class BuyAndHoldPolicy:
    """Equal-weight buy-and-hold: buy once, then let positions drift.

    A reference to *env* is held so that ``env.current_weights`` can be read
    after each step to feed the drifted weights back as the next action,
    preventing any rebalancing turnover.
    """

    def __init__(self, env: PortfolioEnv) -> None:
        self._env = env
        n_assets = env.asset_count  # tickers + cash
        n_tickers = n_assets - 1
        self._initial_action = np.concatenate(
            [np.full(n_tickers, 1.0 / n_tickers, dtype=np.float64), [0.0]]
        )

    def __call__(self, observation: np.ndarray, step: int) -> np.ndarray:
        if step == 0:
            # First action: set equal weight across tickers, zero cash
            return self._initial_action.copy()
        # Subsequent steps: pass the post-return drifted weights as the action.
        # The simplex projection of current_weights is current_weights itself
        # (already on the simplex), so this incurs zero turnover.
        return self._env.current_weights.copy()


def run_buy_and_hold(data: EnvironmentData, cutoffs_path: Path) -> RolloutResult:
    """Run the buy-and-hold baseline over the full test period.

    Parameters
    ----------
    data:
        Validated environment data.
    cutoffs_path:
        Path to ``split_cutoffs.json``.

    Returns
    -------
    RolloutResult for the test period.
    """
    env, start_index = make_test_environment(data, cutoffs_path)
    policy = BuyAndHoldPolicy(env)
    return rollout(env, start_index, policy)


# ---------------------------------------------------------------------------
# HMM regime-switching baseline
# ---------------------------------------------------------------------------


def _aggregate_features(features: pd.DataFrame, tickers: tuple[str, ...]) -> np.ndarray:
    """Compute 2D aggregate feature array (mean_log_return, mean_realized_vol).

    Parameters
    ----------
    features:
        Full market feature dataframe (all splits).
    tickers:
        Ticker symbols to aggregate over.

    Returns
    -------
    Array of shape ``(n_rows, 2)`` — one row per trading date.
    """
    log_ret_cols = [f"{t}__log_return" for t in tickers]
    vol_cols = [f"{t}__realized_volatility_20d" for t in tickers]

    missing_ret = [c for c in log_ret_cols if c not in features.columns]
    missing_vol = [c for c in vol_cols if c not in features.columns]
    if missing_ret or missing_vol:
        raise ValueError(
            f"Missing columns: {missing_ret + missing_vol}. "
            "Ensure market_features.parquet was produced by Stage 1."
        )

    mean_log_ret = features[log_ret_cols].mean(axis=1).to_numpy(dtype=np.float64)
    mean_vol = features[vol_cols].mean(axis=1).to_numpy(dtype=np.float64)
    agg = np.column_stack([mean_log_ret, mean_vol])

    if not np.isfinite(agg).all():
        n_bad = int((~np.isfinite(agg)).any(axis=1).sum())
        raise ValueError(
            f"Aggregate features contain {n_bad} rows with NaN/inf — "
            "check that market_features.parquet has no missing data rows."
        )
    return agg


@dataclass
class HMMResult:
    """Fitted HMM and derived quantities needed for evaluation and reporting."""

    model: GaussianHMM
    n_states: int
    feature_names: tuple[str, ...]      # ("mean_log_return", "mean_realized_vol")
    vol_rank: np.ndarray                # argsort of state mean_realized_vol (ascending)
    equity_fractions: np.ndarray        # equity fraction per state (vol-ranked)
    state_means: np.ndarray             # (n_states, n_features) original state means
    state_covariances: np.ndarray       # (n_states, n_features) diagonal variances
    state_counts_train: np.ndarray      # how many train rows each state was assigned

    def state_summary(self) -> dict[str, Any]:
        """Human-readable per-state statistics for the HMM sanity check."""
        summary: dict[str, Any] = {
            "n_states": self.n_states,
            "feature_names": list(self.feature_names),
            "equity_fractions_by_vol_rank": {
                f"state_{i}_vol_rank_{i}": {
                    "original_state_index": int(self.vol_rank[i]),
                    "mean_log_return": round(float(self.state_means[self.vol_rank[i], 0]), 8),
                    "mean_realized_vol": round(float(self.state_means[self.vol_rank[i], 1]), 8),
                    # equity_fractions is indexed by HMM state, not by vol rank
                    "equity_fraction": round(float(self.equity_fractions[self.vol_rank[i]]), 4),
                    "train_days_assigned": int(self.state_counts_train[self.vol_rank[i]]),
                }
                for i in range(self.n_states)
            },
        }
        # Degenerate check 1: flag if any two states have nearly identical mean vols
        vols = [self.state_means[self.vol_rank[i], 1] for i in range(self.n_states)]
        min_vol_diff = float(min(abs(vols[i] - vols[j]) for i in range(len(vols)) for j in range(i + 1, len(vols))))
        summary["min_pairwise_vol_diff"] = round(min_vol_diff, 8)
        near_identical = bool(min_vol_diff < 1e-5)

        # Degenerate check 2: any state with zero Viterbi-assigned training days
        # is a "phantom state" — EM posteriors touched it but the Viterbi path
        # never visits it.  This means n_states is effectively reduced by 1.
        zero_assignment_states = [
            int(i) for i in range(self.n_states)
            if self.state_counts_train[i] == 0
        ]
        summary["zero_train_assignment_states"] = zero_assignment_states
        summary["states_degenerate_warning"] = bool(near_identical or zero_assignment_states)
        if zero_assignment_states:
            summary["states_degenerate_detail"] = (
                f"HMM states {zero_assignment_states} were never selected on the Viterbi "
                "path during training (phantom states).  The model effectively has fewer "
                "distinct regimes than n_states.  Consider reducing n_states."
            )
        return summary


def fit_hmm(
    features: pd.DataFrame,
    tickers: tuple[str, ...],
    train_end: int,
    n_states: int = 3,
    random_state: int = 42,
) -> HMMResult:
    """Fit a Gaussian HMM on train-split aggregate features only.

    Parameters
    ----------
    features:
        Full market feature dataframe (all rows).  Only rows ``[0, train_end)``
        are used for fitting.
    tickers:
        Ordered tuple of ticker symbols matching the env.
    train_end:
        Exclusive upper bound of the train split (positional index).
        Must match :attr:`env.EnvironmentData.train_end`.
    n_states:
        Number of HMM latent states (2, 3, or 4).
    random_state:
        Seed for reproducible HMM initialisation.

    Returns
    -------
    HMMResult with all quantities needed for allocation and reporting.

    Raises
    ------
    ValueError
        If *n_states* is not in ``{2, 3, 4}`` or if the aggregate features
        contain non-finite values on the train split.
    """
    if n_states not in _EQUITY_FRACTIONS:
        raise ValueError(f"n_states must be 2, 3, or 4; got {n_states}.")

    agg_all = _aggregate_features(features, tickers)
    agg_train = agg_all[:train_end]  # train rows only — no leakage

    if len(agg_train) < n_states * 10:
        raise ValueError(
            f"Only {len(agg_train)} train rows for {n_states} states — "
            "need at least n_states * 10 rows."
        )

    # Use "diag" covariance (independent feature variances per state) rather
    # than "full".  With only 2 features and a relatively homogeneous daily
    # return series, "full" is prone to singular initialisation during EM.
    # "diag" is numerically stable and perfectly appropriate here — the two
    # features (mean log return, mean realized vol) are only weakly correlated.
    #
    # Run multiple random restarts and keep the model with the highest
    # log-likelihood to reduce sensitivity to initialisation.
    n_restarts = 20
    best_model: GaussianHMM | None = None
    best_score = -np.inf
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, 2**31 - 1, size=n_restarts).tolist()

    import logging as _logging
    import warnings as _warnings

    _hmmlearn_logger = _logging.getLogger("hmmlearn")
    for seed in seeds:
        candidate = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=500,
            tol=1e-5,
            random_state=int(seed),
        )
        try:
            # Suppress per-restart convergence noise from hmmlearn's logger and
            # Python warnings — we report convergence status of the winner below.
            prev_level = _hmmlearn_logger.level
            _hmmlearn_logger.setLevel(_logging.ERROR)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                candidate.fit(agg_train)
            _hmmlearn_logger.setLevel(prev_level)
            score = float(candidate.score(agg_train))
        except Exception:  # noqa: BLE001
            _hmmlearn_logger.setLevel(prev_level)
            continue
        if score > best_score:
            best_score = score
            best_model = candidate

    if best_model is None:
        raise RuntimeError(
            f"All {n_restarts} HMM initialisation restarts failed. "
            "Check that agg_train contains finite, non-constant values."
        )

    model = best_model
    if not model.monitor_.converged:
        print(
            f"[WARNING] Best HMM (n_states={n_states}) did not fully converge "
            f"after {model.monitor_.iter} EM iterations (score={best_score:.4f}). "
            "State assignments may be marginally suboptimal.",
            file=sys.stderr,
        )

    # Decode train states to measure occupancy and rank by volatility
    train_states = model.predict(agg_train)
    state_counts = np.bincount(train_states, minlength=n_states)

    # means shape: (n_states, 2) — column 1 is mean_realized_vol
    means = model.means_  # (n_states, n_features)
    vol_rank = np.argsort(means[:, 1])  # ascending: lowest vol state first

    # Map equity fractions to the vol-ranked states
    fractions_by_rank = np.asarray(_EQUITY_FRACTIONS[n_states], dtype=np.float64)
    # equity_fractions[state_index] = fraction for that state
    equity_fractions_per_state = np.empty(n_states, dtype=np.float64)
    for rank_i, state_i in enumerate(vol_rank):
        equity_fractions_per_state[state_i] = fractions_by_rank[rank_i]

    covs = model.covars_  # (n_states, n_features, n_features) for "full"
    feature_names = ("mean_log_return", "mean_realized_vol")

    return HMMResult(
        model=model,
        n_states=n_states,
        feature_names=feature_names,
        vol_rank=vol_rank,
        equity_fractions=equity_fractions_per_state,
        state_means=means,
        state_covariances=covs,
        state_counts_train=state_counts,
    )


class HMMPolicy:
    """HMM regime-switching policy for the test-period rollout.

    At each step the current aggregate observation (mean_log_return,
    mean_realized_vol) is decoded to a regime state.  The equity fraction for
    that state is distributed equally across all tickers; the remainder goes to
    cash.

    Because hmmlearn's ``predict`` method requires a *sequence*, we maintain a
    running history of aggregate observations and decode the full sequence at
    each step, taking the last decoded state.  This matches the online
    forward-pass semantics (we use all available past observations up to and
    including the current day).
    """

    def __init__(
        self,
        hmm_result: HMMResult,
        features: pd.DataFrame,
        tickers: tuple[str, ...],
        test_start_pos: int,
        lag_features: bool = False,
        stickiness: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        hmm_result:
            Fitted HMM result from :func:`fit_hmm`.
        features:
            Full market feature dataframe (all rows, all dates).
        tickers:
            Ordered ticker symbols matching the env.
        test_start_pos:
            Positional index of the first test date in *features*.
            Aggregate observations starting from this row will be decoded.
        lag_features:
            If True, uses aggregate observations starting from ``test_start_pos - 1``
            so that allocation at time t uses features strictly up to time t (no lookahead).
        stickiness:
            Self-transition bias in [0, 1).  0.0 leaves the fitted transmat
            unchanged; higher values bias toward remaining in the current state.
        """
        self._hmm = hmm_result
        if stickiness > 0.0:
            self._hmm.model.transmat_ = apply_stickiness(
                self._hmm.model.transmat_, stickiness,
            )
        self._n_tickers = len(tickers)

        # Pre-compute aggregate observations for all test rows
        agg_all = _aggregate_features(features, tickers)
        if lag_features:
            self._agg_test = agg_all[test_start_pos - 1 :]
        else:
            self._agg_test = agg_all[test_start_pos:]
        self._step_buffer: list[np.ndarray] = []

    def __call__(self, observation: np.ndarray, step: int) -> np.ndarray:
        # Accumulate observations and decode incrementally
        self._step_buffer.append(self._agg_test[step])
        seq = np.vstack(self._step_buffer)
        decoded = self._hmm.model.predict(seq)
        current_state = int(decoded[-1])

        equity_fraction = float(self._hmm.equity_fractions[current_state])
        n_assets = self._n_tickers + 1  # tickers + cash
        action = np.zeros(n_assets, dtype=np.float64)
        if equity_fraction > 0.0:
            action[:self._n_tickers] = equity_fraction / self._n_tickers
        action[-1] = 1.0 - equity_fraction  # remainder to cash
        return action

    def allocate_soft(
        self,
        observation: np.ndarray,
        step: int,
        state_equity_weights: np.ndarray,
    ) -> np.ndarray:
        """Blend allocation by state posterior probabilities instead of hard decoding.

        Parameters
        ----------
        observation:
            Current environment observation (unused; kept for action_fn signature).
        step:
            Current step index into the test window.
        state_equity_weights:
            Array of length ``n_states`` giving each regime's target equity
            allocation (e.g. ``[1.0, 0.1]`` for a 2-state model).
        """
        self._step_buffer.append(self._agg_test[step])
        seq = np.vstack(self._step_buffer)
        posterior = self._hmm.model.predict_proba(seq)[-1]  # (n_states,)
        equity_fraction = float(np.dot(posterior, state_equity_weights))
        n_assets = self._n_tickers + 1
        action = np.zeros(n_assets, dtype=np.float64)
        if equity_fraction > 0.0:
            action[: self._n_tickers] = equity_fraction / self._n_tickers
        action[-1] = 1.0 - equity_fraction
        return action


def run_hmm_regime(
    data: EnvironmentData,
    features: pd.DataFrame,
    cutoffs_path: Path,
    n_states: int = 3,
    random_state: int = 42,
    lag_features: bool = False,
    stickiness: float = 0.0,
) -> tuple[RolloutResult, HMMResult]:
    """Fit the HMM and roll out the regime-switching policy over the test period.

    Parameters
    ----------
    data:
        Validated environment data.
    features:
        Full market feature dataframe (used to extract HMM training features
        and test-period aggregate observations).
    cutoffs_path:
        Path to ``split_cutoffs.json``.
    n_states:
        Number of HMM hidden states (2 or 3).
    random_state:
        Seed for reproducible HMM initialisation.
    lag_features:
        If True, uses aggregate features strictly up to day t (no lookahead).
    stickiness:
        Self-transition bias applied to the fitted transition matrix.

    Returns
    -------
    result:
        Rollout diagnostics for the test period.
    hmm_result:
        Fitted HMM with state characteristics for reporting.
    """
    cutoffs = json.loads(cutoffs_path.read_text(encoding="utf-8"))
    test_start_date = pd.Timestamp(cutoffs["test"]["start"])
    test_start_pos = int(data.dates.get_loc(test_start_date))

    hmm_result = fit_hmm(
        features=features,
        tickers=data.tickers,
        train_end=data.train_end,
        n_states=n_states,
        random_state=random_state,
    )

    env, start_index = make_test_environment(data, cutoffs_path)
    policy = HMMPolicy(
        hmm_result=hmm_result,
        features=features,
        tickers=data.tickers,
        test_start_pos=test_start_pos,
        lag_features=lag_features,
        stickiness=stickiness,
    )
    result = rollout(env, start_index, policy)
    return result, hmm_result


# ---------------------------------------------------------------------------
# Summary printing
# ---------------------------------------------------------------------------


def print_summary(
    bh_result: RolloutResult,
    hmm_result_rollout: RolloutResult,
    hmm_model: HMMResult,
) -> None:
    """Print a human-readable summary of both baselines to stdout."""
    separator = "=" * 60

    print(separator)
    print("STAGE 5 BASELINES — TEST PERIOD SUMMARY")
    print(separator)
    print(f"Test dates: {bh_result.dates[0]}  →  {bh_result.dates[-1]}")
    print(f"Test steps: {len(bh_result.net_returns)}")
    print()

    print("Buy-and-Hold (equal-weight, 8 tickers, no cash)")
    print("-" * 40)
    bh_sum = bh_result.summary()
    print(f"  Cumulative return : {bh_sum['cumulative_return']:+.4%}")
    print(f"  Annualized Sharpe : {bh_sum['annualized_sharpe']:.4f}")
    print(f"  Mean daily turnover: {bh_sum['mean_daily_turnover']:.6f}")
    print()

    print(f"HMM Regime-Switching ({hmm_model.n_states} states, Gaussian HMM)")
    print("-" * 40)
    hmm_sum = hmm_result_rollout.summary()
    print(f"  Cumulative return : {hmm_sum['cumulative_return']:+.4%}")
    print(f"  Annualized Sharpe : {hmm_sum['annualized_sharpe']:.4f}")
    print(f"  Mean daily turnover: {hmm_sum['mean_daily_turnover']:.6f}")
    print()

    print("HMM State Characteristics (fitted on train split only)")
    print("-" * 40)
    state_sum = hmm_model.state_summary()
    print(f"  n_states: {state_sum['n_states']}")
    print(f"  Features: {state_sum['feature_names']}")
    print(f"  Min pairwise vol diff between states: "
          f"{state_sum['min_pairwise_vol_diff']:.2e}")
    if state_sum["states_degenerate_warning"]:
        if state_sum.get("zero_train_assignment_states"):
            print(f"  *** WARNING: states {state_sum['zero_train_assignment_states']} "
                  "never appear in Viterbi path (phantom states). ***")
            if "states_degenerate_detail" in state_sum:
                print(f"  *** {state_sum['states_degenerate_detail']} ***")
        if state_sum["min_pairwise_vol_diff"] < 1e-5:
            print("  *** WARNING: states may be degenerate (vol diff < 1e-5) ***")
    print()
    for rank_i in range(hmm_model.n_states):
        key = f"state_{rank_i}_vol_rank_{rank_i}"
        s = state_sum["equity_fractions_by_vol_rank"][key]
        print(
            f"  Vol rank {rank_i} (HMM state {s['original_state_index']}): "
            f"mean_log_ret={s['mean_log_return']:+.6f}, "
            f"mean_vol={s['mean_realized_vol']:.6f}, "
            f"equity_fraction={s['equity_fraction']:.2f}, "
            f"train_days={s['train_days_assigned']}"
        )
    print(separator)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 5 buy-and-hold and HMM baselines on the test split."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/processed/market_features.parquet"),
        help="Path to market_features.parquet (Stage 1 output).",
    )
    parser.add_argument(
        "--latents",
        type=Path,
        default=Path("data/processed/latent_states.parquet"),
        help="Path to latent_states.parquet (Stage 2 output).",
    )
    parser.add_argument(
        "--cutoffs",
        type=Path,
        default=Path("data/processed/split_cutoffs.json"),
        help="Path to split_cutoffs.json (Stage 1 output).",
    )
    parser.add_argument(
        "--hmm-states",
        type=int,
        default=3,
        choices=[2, 3, 4],
        help="Number of Gaussian HMM hidden states (default: 3).",
    )
    parser.add_argument(
        "--hmm-seed",
        type=int,
        default=42,
        help="Random seed for HMM initialisation (default: 42).",
    )
    parser.add_argument(
        "--lag-features",
        action="store_true",
        help="Use strictly past-day features (lag-1) for zero lookahead alignment.",
    )
    parser.add_argument(
        "--hmm-stickiness",
        type=float,
        default=0.0,
        help="Self-transition bias in [0,1). 0.0 = original fitted HMM. "
             "Use 0.01 / 0.05 to mirror RL turnover-penalty lambda values.",
    )
    parser.add_argument(
        "--soft-allocation",
        action="store_true",
        help="Use soft posterior-blended allocation instead of hard Viterbi decoding.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON results (e.g. data/processed/baselines_results.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load data
    data = load_environment_data(args.features, args.latents, args.cutoffs)
    features = pd.read_parquet(args.features)

    # Run buy-and-hold
    bh_result = run_buy_and_hold(data, args.cutoffs)

    # Run HMM regime-switching
    hmm_rollout, hmm_model = run_hmm_regime(
        data=data,
        features=features,
        cutoffs_path=args.cutoffs,
        n_states=args.hmm_states,
        random_state=args.hmm_seed,
        lag_features=args.lag_features,
        stickiness=args.hmm_stickiness,
    )

    # Optionally override with soft posterior allocation
    if args.soft_allocation:
        cutoffs = json.loads(args.cutoffs.read_text(encoding="utf-8"))
        test_start_pos = int(data.dates.get_loc(pd.Timestamp(cutoffs["test"]["start"])))
        equity_fractions_by_rank = np.asarray(_EQUITY_FRACTIONS[args.hmm_states], dtype=np.float64)
        vol_rank = hmm_model.vol_rank
        state_equity_weights = np.empty(args.hmm_states, dtype=np.float64)
        for rank_i, state_i in enumerate(vol_rank):
            state_equity_weights[state_i] = equity_fractions_by_rank[rank_i]

        soft_env, soft_start = make_test_environment(data, args.cutoffs)
        soft_policy = HMMPolicy(
            hmm_model, features, data.tickers, test_start_pos,
            lag_features=args.lag_features, stickiness=args.hmm_stickiness,
        )
        hmm_rollout = rollout(soft_env, soft_start,
                              lambda obs, step: soft_policy.allocate_soft(obs, step, state_equity_weights))

    # Print human-readable summary
    print_summary(bh_result, hmm_rollout, hmm_model)

    # Optionally save machine-readable JSON
    if args.output is not None:
        results = {
            "test_date_start": bh_result.dates[0],
            "test_date_end": bh_result.dates[-1],
            "test_steps": len(bh_result.net_returns),
            "buy_and_hold": bh_result.summary(),
            "hmm_regime": hmm_rollout.summary(),
            "hmm_state_characteristics": hmm_model.state_summary(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
